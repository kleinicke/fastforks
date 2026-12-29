// `fvm_r3.cu` for AMD GPUs: the grouped conv on the matrix instructions of RDNA 3 (`../hip/fused_conv.h`), the stem conv with its pool
// as loops (unrolled it had 39 KB of code, and every launch loads its code again), the others as they are.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

struct EpiArgs {
    __half* y;
    long long ldy;
    int act;
};
#include "fused_conv.h"
DEVICE void store(EpiArgs const& e, long long p, int n, int, float (&v)[8]) {
    activate(v, e.act);
    put8(e.y + p * e.ldy + n, pack(v));
}

#define fvm_gconv2 nvidia_gconv2
#define fvm_stem_pool nvidia_stem_pool
#include "fvm_r3.cu"
#undef fvm_gconv2
#undef fvm_stem_pool

namespace amd {

// One group per blockIdx.y: a conv of `p.C` of the `p.ldx` channels of x, `p.K` filters.
template <class F>
__global__ __attribute__((amdgpu_flat_work_group_size(F::Threads, F::Threads))) void group_kernel(Params P) {
    const int g = blockIdx.y, rows = P.p.N * P.p.P * P.p.Q, across = (P.p.K + F::TN - 1) / F::TN;
    P.p.x += g * P.p.C;
    P.p.w += (long long)g * P.p.K * P.p.R * P.p.S * P.p.C;
    if (P.p.bias) P.p.bias += g * P.p.K;
    P.e.y += g * P.p.K;
    F::run(P, blockIdx.x / across * F::TM, blockIdx.x % across * F::TN, rows);
}

template <class F>
int run(Conv const& p, EpiArgs const& e, int groups, cudaStream_t st) {
    const int rows = p.N * p.P * p.Q;
    const Params P{p, e, p.P * p.Q, p.P * p.Q, p.Q};
    group_kernel<F><<<dim3((rows + F::TM - 1) / F::TM * ((p.K + F::TN - 1) / F::TN), groups), F::Threads, F::Bytes, st>>>(P);
    return (int)cudaGetLastError();
}

// n / d of small whole numbers (n < 2^22), with inv = 1 / d: an integer division takes some 30 instructions
DEVICE int quotient(int n, float inv) { return int((n + .5f) * inv); }

template <class T> struct Plain { typedef T type; };
template <> struct Plain<__half> { typedef _Float16 type; };  // what a vector can hold

// `stem_pool_kernel` of the other file
template <int K, int KG, int RT, int CT, int SST, int PKT, class T>
__global__ void __launch_bounds__(NTH) stem_pool_kernel(const T* __restrict__ x, const __half* __restrict__ w,
                                                        const __half* __restrict__ b, __half* __restrict__ y, int N, int C_,
                                                        int H, int W, int P, int Q, int R_, int S_, int sh_, int sw_, int ph,
                                                        int pw, int act, int PK_, int PS, int PP, int P2, int Q2, int SH,
                                                        int SW, int IH, int IW, int tq_n) {
    const int R = RT ? RT : R_, S = RT ? RT : S_, C = CT ? CT : C_, sh = SST ? SST : sh_, sw = SST ? SST : sw_;
    const int PK = PKT ? PKT : PK_;
    // K == 64: 8 chunks XOR-swizzled by pixel; else row padding with (KS / 8) odd. Both: 16-B accesses conflict-free
    constexpr int KS = K == 64 ? 64 : (K / 8) % 2 ? K + 16 : K + 8;
    auto sidx = [](int px, int c8) { return px * KS + (K == 64 ? (c8 ^ (px & 7)) : c8) * 8; };
    extern __shared__ __align__(16) unsigned char smem[];
    __half* st = reinterpret_cast<__half*>(smem);                    // [SH * SW][KS]
    __half* ws = st + SH * SW * KS;                                  // [R * S * C][K]
    __half* xs = ws + ((R * S * C * K + 7) / 8) * 8;                 // [C][IH][IW]
    const int tid = threadIdx.x;
    const int n = blockIdx.y;
    const int tp0 = (blockIdx.x / tq_n) * TP, tq0 = (blockIdx.x % tq_n) * TQ;
    const int sp0 = tp0 * PS - PP, sq0 = tq0 * PS - PP;              // stem tile origin (stem output coords)
    const int ih0 = sp0 * sh - ph, iw0 = sq0 * sw - pw;              // input patch origin
    const int nw = R * S * C * K;
    for (int i = tid * 8; i < nw; i += NTH * 8) *reinterpret_cast<uint4*>(ws + i) = __ldg(reinterpret_cast<const uint4*>(w + i));
    const long long HW = (long long)H * W;
    const T* xn = x + (long long)n * C * HW;
    const float per_map = 1.f / (SH * SW), per_line = 1.f / SW;
    // Four pixels of a row at a time: 5 loads per thread instead of 18, all on their way at once
    const int pieces = (IW + 3) / 4, tot = C * IH * pieces;
    const float per_plane = 1.f / (IH * pieces), per_row = 1.f / pieces;
#pragma clang loop unroll(disable)
    for (int first = tid; first < tot; first += 5 * NTH) {
        typedef typename Plain<T>::type Value;
        typedef Value Four __attribute__((ext_vector_type(4), aligned(sizeof(T))));
        Four v[5] = {};
        int at[5], left[5];
#pragma unroll
        for (int j = 0; j < 5; ++j) {
            const int i = min(first + j * NTH, tot - 1), c = quotient(i, per_plane), k = i - c * (IH * pieces), row = quotient(k, per_row);
            const int from = (k - row * pieces) * 4, iw = iw0 + from, ih = ih0 + row, inside = max(0, min(iw, W - 4));
            at[j] = (c * IH + row) * IW + from, left[j] = first + j * NTH < tot ? IW - from : 0;  // threads past the end store nothing
            if (ih >= 0 && ih < H && iw > -4 && iw < W && W >= 4) {
                const Four got = *reinterpret_cast<GLOBAL Four*>((uintptr_t)(xn + c * HW + (long long)ih * W + inside));
                const int off = iw - inside;  // not 0 at an edge: the pixels outside are 0
                v[j] = got;
                if (off)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int t = e + off;
                        v[j][e] = t == 0 ? got[0] : t == 1 ? got[1] : t == 2 ? got[2] : t == 3 ? got[3] : Value(0);
                    }
            } else if (ih >= 0 && ih < H && W < 4)
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    if (iw + e >= 0 && iw + e < W) v[j][e] = (Value)(float)xn[c * HW + (long long)ih * W + iw + e];
        }
#pragma unroll
        for (int j = 0; j < 5; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e)
                if (e < left[j]) xs[at[j] + e] = __float2half_rn((float)v[j][e]);
    }
    __syncthreads();
    const int npx = SH * SW;
    const __half2 ninf = __half2(__ushort_as_half(0xfc00), __ushort_as_half(0xfc00));
    constexpr int NG = K / KG;
    for (int it = tid; it < npx * NG; it += NTH) {
        const int kg = quotient(it, per_map), px = it - kg * npx, ty = quotient(px, per_line), tx = px - ty * SW;
        int sp = sp0 + ty, sq = sq0 + tx;
        if (sp < 0 || sp >= P || sq < 0 || sq >= Q) {
            __half2 o[4] = {ninf, ninf, ninf, ninf};
#pragma unroll
            for (int u = 0; u < KG / 8; ++u) *reinterpret_cast<uint4*>(st + sidx(px, kg * (KG / 8) + u)) = *reinterpret_cast<uint4*>(o);
            continue;
        }
        __half2 acc[KG / 2];
#pragma unroll
        for (int j = 0; j < KG / 2; ++j) acc[j] = __float2half2_rn(0.f);
        const __half* xp = xs + (ty * sh) * IW + tx * sw;
        const __half* wp = ws + kg * KG;
#pragma clang loop unroll(disable)
        for (int r = 0; r < R; ++r)
#pragma clang loop unroll(disable)
            for (int s2 = 0; s2 < S; ++s2)
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    __half2 xv = __half2half2(xp[(c * IH + r) * IW + s2]);
                    const __half* wt = wp + ((r * S + s2) * C + c) * K;
#pragma unroll
                    for (int u = 0; u < KG / 8; ++u) {
                        uint4 wv = *reinterpret_cast<const uint4*>(wt + u * 8);
                        const __half2* hw = reinterpret_cast<const __half2*>(&wv);
#pragma unroll
                        for (int j = 0; j < 4; ++j) acc[u * 4 + j] = __hfma2(xv, hw[j], acc[u * 4 + j]);
                    }
                }
#pragma clang loop unroll(disable)
        for (int u = 0; u < KG / 8; ++u) {
            float v[8];
            const __half* from = b + kg * KG + u * 8;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 two = __half22float2(acc[j]);
                v[2 * j] = two.x + (b ? __half2float(from[2 * j]) : 0.f), v[2 * j + 1] = two.y + (b ? __half2float(from[2 * j + 1]) : 0.f);
            }
            activate(v, act);
            put8(st + sidx(px, kg * (KG / 8) + u), pack(v));
#pragma unroll
            for (int j = 4; j < KG / 2; ++j) acc[j - 4] = acc[j];
        }
    }
    __syncthreads();
    for (int it = tid; it < TP * TQ * (K / 8); it += NTH) {
        int c8 = it % (K / 8), op = it / (K / 8);
        int pp = tp0 + op / TQ, pq = tq0 + op % TQ;
        if (pp >= P2 || pq >= Q2) continue;
        int ly = (op / TQ) * PS, lx = (op % TQ) * PS;
        __half2 m[4] = {ninf, ninf, ninf, ninf};
#pragma unroll
        for (int r = 0; r < PK; ++r)
#pragma unroll
            for (int s2 = 0; s2 < PK; ++s2) {
                uint4 v = *reinterpret_cast<const uint4*>(st + sidx((ly + r) * SW + lx + s2, c8));
                const __half2* hv = reinterpret_cast<const __half2*>(&v);
#pragma unroll
                for (int j = 0; j < 4; ++j) m[j] = __hmax2(m[j], hv[j]);
            }
        reinterpret_cast<uint4*>(y + (((long long)n * P2 + pp) * Q2 + pq) * K)[c8] = *reinterpret_cast<uint4*>(m);
    }
}

}  // namespace amd

// As in the other file; `cfg` is not used: of 8 tiles the smallest is the fastest or within 4 % on all 8 shapes measured (RegNet, ResNeXt).
extern "C" int fvm_gconv2(const void* x, const void* w, const void* bias, void* y, int N, int H, int W, int C, int K, int GW, int R,
                          int S, int sh, int sw, int ph, int pw, int act, int ldy, int, cudaStream_t st) {
    const int groups = C / GW;
    Conv p = conv2d(x, w, N, H, W, GW, K / groups, R, S, ph, pw, sh, sw, bias);
    p.ldx = C;
    const EpiArgs e{(__half*)y, ldy, act};
    if ((uintptr_t(x) | uintptr_t(w) | uintptr_t(bias)) % 16) return 1;
    return amd::run<Alone<1, 2, false>>(p, e, groups, st);
}

// As in the other file.
extern "C" int fvm_stem_pool(const void* x, int f32, const void* w_t, const void* bias, void* y, int N, int C, int H, int W,
                             int K, int R, int S, int sh, int sw, int ph, int pw, int act, int pk, int ps, int pp, int P2,
                             int Q2, cudaStream_t st) {
    int P = (H + 2 * ph - R) / sh + 1, Q = (W + 2 * pw - S) / sw + 1;
    int SH = (TP - 1) * ps + pk, SW = (TQ - 1) * ps + pk;
    int IH = (SH - 1) * sh + R, IW = (SW - 1) * sw + S;
    int KS = K == 64 ? 64 : (K / 8) % 2 ? K + 16 : K + 8;
    int smem = (SH * SW * KS + ((R * S * C * K + 7) / 8) * 8 + C * IH * IW) * 2;
    smem = (smem + 15) / 16 * 16;
    int tp_n = (P2 + TP - 1) / TP, tq_n = (Q2 + TQ - 1) / TQ;
    dim3 grid(tp_n * tq_n, N);
    const __half* wp = (const __half*)w_t; const __half* bp = (const __half*)bias;
    __half* yp = (__half*)y;
    bool fast = R == 3 && S == 3 && C == 3 && sh == 2 && sw == 2 && pk == 3;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 64) return 1;
#define SP_L(KK, KG, RT, CT, SST, PKT, TT)                                                                               \
    {                                                                                                                     \
        auto kern = amd::stem_pool_kernel<KK, KG, RT, CT, SST, PKT, TT>;                                                       \
        static int attr[64] = {};                                                                                         \
        if (smem > attr[dev]) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); attr[dev] = smem; } \
        kern<<<grid, NTH, smem, st>>>((const TT*)x, wp, bp, yp, N, C, H, W, P, Q, R, S, sh, sw, ph, pw, act, pk, ps, pp, \
                                      P2, Q2, SH, SW, IH, IW, tq_n);                                                      \
    }
#define SP_T(KK, KG, RT, CT, SST, PKT)                                                                                    \
    if (f32) SP_L(KK, KG, RT, CT, SST, PKT, float)                                                                        \
    else SP_L(KK, KG, RT, CT, SST, PKT, __half)
#define SP_K(KK, KG)                                                                                                      \
    if (K == KK) {                                                                                                        \
        if (fast) SP_T(KK, KG, 3, 3, 2, 3) else SP_T(KK, KG, 0, 0, 0, 0)                                                  \
        return (int)cudaGetLastError();                                                                                   \
    }
    SP_K(16, 16) SP_K(24, 8) SP_K(32, 16) SP_K(40, 8) SP_K(48, 16) SP_K(64, 16)
#undef SP_K
#undef SP_T
#undef SP_L
    return 1;
}
