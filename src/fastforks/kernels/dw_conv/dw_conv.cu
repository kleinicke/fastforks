// Depthwise convolution over channels-last fp16, fully unrolled over the R x S taps (fvm_conv's dwconv_tw loops them at
// run time: no loads in flight across taps, latency bound on the small maps of HGNetV2 / mobile nets).
// Same bits as dwconv_tw: fp32 accumulation from the bias, taps r then s ascending, out-of-bounds taps skipped.
// Extras: pixel strides `ldx` / `ldy` (read / write a channel slice of a wider tensor) and an optional scalar added after
// the activation, rounded as a separate fp16 `y.add_(shift)` would be (HGNetV2's folded affine block).
#include <cuda_fp16.h>

__device__ __forceinline__ float act_f(float v, int act) {
    switch (act) {
        case 1: return fmaxf(v, 0.f);
        case 2: return fminf(fmaxf(v, 0.f), 6.f);
        case 3: return v / (1.f + __expf(-v));
        case 4: return v * fminf(fmaxf(v + 3.f, 0.f), 6.f) * (1.f / 6.f);
        case 5: return 0.5f * v * (1.f + erff(v * 0.70710678118654752f));
        case 6: return 0.5f * v * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    }
    return v;
}

template <int V> struct Vec;
template <> struct Vec<2> { using T = unsigned int; };
template <> struct Vec<4> { using T = uint2; };
template <> struct Vec<8> { using T = uint4; };

template <int V>
__device__ __forceinline__ void to_float(const typename Vec<V>::T& v, float* f) {
    const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
    for (int k = 0; k < V / 2; ++k) { float2 t = __half22float2(h[k]); f[2 * k] = t.x; f[2 * k + 1] = t.y; }
}

// one thread = V channels x TW consecutive output columns; x [N, H, W, *] with pixel stride ldx, w [R, S, C], y [N, P,
// Q, *] with pixel stride ldy (elements)
template <int R, int S, int ST, int V, int TW>
__device__ __forceinline__ void dw(const __half* __restrict__ x, const __half* __restrict__ w, const __half* __restrict__ b,
                                   __half* __restrict__ y, int N, int H, int W, int CV, int P, int Q, int ph, int pw, int ldx,
                                   int ldy, int act, float shift, int lab) {
    using T = typename Vec<V>::T;
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    int QT = (Q + TW - 1) / TW;
    if (i >= (long long)N * P * QT * CV) return;
    int c = i % CV; long long t = i / CV; int qt = t % QT; t /= QT; int p = t % P; int n = t / P;
    int q0 = qt * TW;
    float acc[TW][V];
    float bb[V];
    if (b) to_float<V>(__ldg(reinterpret_cast<const T*>(b) + c), bb);
    else
#pragma unroll
        for (int k = 0; k < V; ++k) bb[k] = 0.f;
#pragma unroll
    for (int j = 0; j < TW; ++j)
#pragma unroll
        for (int k = 0; k < V; ++k) acc[j][k] = bb[k];
    constexpr int L = (TW - 1) * ST + S;
    const T* wv = reinterpret_cast<const T*>(w) + c;
    const int C = CV * V;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        int h = p * ST - ph + r;
        bool hok = (unsigned)h < (unsigned)H;
        const __half* xrow = x + ((long long)n * H + (hok ? h : 0)) * W * ldx + c * V;
#pragma unroll
        for (int l = 0; l < L; ++l) {
            int ww = q0 * ST - pw + l;
            bool ok = hok && (unsigned)ww < (unsigned)W;
            T v = ok ? __ldg(reinterpret_cast<const T*>(xrow + (long long)ww * ldx)) : T{};
            float xv[V];
            to_float<V>(v, xv);
#pragma unroll
            for (int j = 0; j < TW; ++j) {
                int s2 = l - j * ST;
                if (s2 < 0 || s2 >= S) continue;  // compile time
                float g[V];
                to_float<V>(__ldg(wv + (r * S + s2) * (C / V)), g);
#pragma unroll
                for (int k = 0; k < V; ++k) acc[j][k] = ok ? __fmaf_rn(xv[k], g[k], acc[j][k]) : acc[j][k];
            }
        }
    }
#pragma unroll
    for (int j = 0; j < TW; ++j) {
        int q = q0 + j;
        if (q >= Q) break;
        __align__(16) __half o[V];
#pragma unroll
        for (int k = 0; k < V; ++k) {
            __half h = __float2half(act_f(acc[j][k], act));
            o[k] = lab ? __float2half(__half2float(h) + shift) : h;
        }
        *reinterpret_cast<T*>(y + (((long long)n * P + p) * Q + q) * ldy + c * V) = *reinterpret_cast<T*>(o);
    }
}

#define DW(R, ST, V, TW)                                                                                                   \
    extern "C" __global__ void __launch_bounds__(256) dw_k##R##_s##ST##_v##V##_t##TW(                                     \
        const __half* x, const __half* w, const __half* b, __half* y, int N, int H, int W, int CV, int P, int Q, int ph,   \
        int pw, int ldx, int ldy, int act, float shift, int lab) {                                                         \
        dw<R, R, ST, V, TW>(x, w, b, y, N, H, W, CV, P, Q, ph, pw, ldx, ldy, act, shift, lab);                             \
    }
#define DW_V(R, ST, V) DW(R, ST, V, 1) DW(R, ST, V, 2)
#define DW_RS(R, ST) DW_V(R, ST, 2) DW_V(R, ST, 4) DW_V(R, ST, 8)
DW_RS(3, 1)
DW_RS(3, 2)
DW_RS(5, 1)
DW_RS(5, 2)
DW_RS(7, 1)
DW_RS(7, 2)

// ConvNeXt block front: 7 x 7 depthwise conv (stride 1, zero padding 3) of C channels + bias, rounded to fp16 (the
// conv's bits: the dw_k7_s1 tap order from the bias), then LayerNorm over the C channels in fp32 (two-pass; weight g,
// bias be, eps) -> packed fp16 y [N, H, W, C]. x [N, H, W, *] with pixel stride ldx, w [7, 7, C], b / g / be [C], all
// fp16. Block (C / 8, LN_ROWS), grid (segments / LN_ROWS, N): one thread = 8 channels of LN_TX consecutive pixels of
// one row, so each input vector is loaded once per tap row (the schedule of raft_flow's dwconv7_ln_384).
template <int C, int LN_TX, int LN_ROWS>
__device__ __forceinline__ void dw7_ln(const __half* __restrict__ x, int ldx, const __half* __restrict__ w,
                                       const __half* __restrict__ b, const __half* __restrict__ g,
                                       const __half* __restrict__ be, float eps, __half* __restrict__ y, int H, int W) {
    constexpr int CV = C / 8;
    __shared__ float red[LN_ROWS][LN_TX][CV];
    __shared__ float stat[LN_ROWS][LN_TX];
    const int cv = threadIdx.x, ty = threadIdx.y, c0 = cv * 8;
    const int spr = (W + LN_TX - 1) / LN_TX;
    const long long seg = (long long)blockIdx.x * LN_ROWS + ty;
    const bool live = seg < (long long)H * spr;
    const int row = live ? (int)(seg / spr) : 0, x0 = live ? (int)(seg % spr) * LN_TX : 0;
    x += (long long)blockIdx.y * H * W * ldx;
    y += (long long)blockIdx.y * H * W * C;
    float acc[LN_TX][8];
    {
        float bb[8];
        to_float<8>(__ldg(reinterpret_cast<const uint4*>(b + c0)), bb);
#pragma unroll
        for (int o = 0; o < LN_TX; ++o)
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[o][k] = bb[k];
    }
    if (live) {
#pragma unroll 1
        for (int ky = 0; ky < 7; ++ky) {
            const int iy = row + ky - 3;
            if (iy < 0 || iy >= H) continue;
            uint4 wh[7];  // fp16, widened at use: 80 registers, 2 blocks per SM (fp32 weights: 152, 1 block)
#pragma unroll
            for (int kx = 0; kx < 7; ++kx) wh[kx] = __ldg(reinterpret_cast<const uint4*>(w + (ky * 7 + kx) * C + c0));
#pragma unroll
            for (int ix = 0; ix < LN_TX + 6; ++ix) {
                const int gx = x0 + ix - 3;
                if (gx < 0 || gx >= W) continue;
                float f[8];
                to_float<8>(__ldg(reinterpret_cast<const uint4*>(x + ((long long)iy * W + gx) * ldx + c0)), f);
#pragma unroll
                for (int kx = 0; kx < 7; ++kx) {
                    const int o = ix - kx;
                    if (o < 0 || o >= LN_TX) continue;
                    float wr[8];
                    to_float<8>(wh[kx], wr);
#pragma unroll
                    for (int k = 0; k < 8; ++k) acc[o][k] = __fmaf_rn(f[k], wr[k], acc[o][k]);
                }
            }
        }
    }
#pragma unroll
    for (int o = 0; o < LN_TX; ++o) {
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            acc[o][k] = __half2float(__float2half(acc[o][k]));
            s += acc[o][k];
        }
        red[ty][o][cv] = s;
    }
    __syncthreads();
    if (cv < LN_TX) {
        float s = 0.f;
        for (int i = 0; i < CV; ++i) s += red[ty][cv][i];
        stat[ty][cv] = s / (float)C;
    }
    __syncthreads();
    float mean[LN_TX];
#pragma unroll
    for (int o = 0; o < LN_TX; ++o) {
        mean[o] = stat[ty][o];
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) s += (acc[o][k] - mean[o]) * (acc[o][k] - mean[o]);
        red[ty][o][cv] = s;
    }
    __syncthreads();
    if (cv < LN_TX) {
        float s = 0.f;
        for (int i = 0; i < CV; ++i) s += red[ty][cv][i];
        stat[ty][cv] = rsqrtf(s / (float)C + eps);
    }
    __syncthreads();
    if (!live) return;
    float gg[8], bb[8];
    to_float<8>(__ldg(reinterpret_cast<const uint4*>(g + c0)), gg);
    to_float<8>(__ldg(reinterpret_cast<const uint4*>(be + c0)), bb);
#pragma unroll
    for (int o = 0; o < LN_TX; ++o) {
        if (x0 + o >= W) break;
        const float r = stat[ty][o];
        __align__(16) __half v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = __float2half((acc[o][k] - mean[o]) * r * gg[k] + bb[k]);
        *reinterpret_cast<uint4*>(y + ((long long)row * W + x0 + o) * C + c0) = *reinterpret_cast<const uint4*>(v);
    }
}
extern "C" __global__ void __launch_bounds__(768 / 8 * 4, 2) dw7_ln_c768(
    const __half* x, int ldx, const __half* w, const __half* b, const __half* g, const __half* be, float eps, __half* y,
    int H, int W) {
    dw7_ln<768, 4, 4>(x, ldx, w, b, g, be, eps, y, H, W);  // LN_TX 4, LN_ROWS 4: _LN_TX / _LN_ROWS in __init__.py
}
