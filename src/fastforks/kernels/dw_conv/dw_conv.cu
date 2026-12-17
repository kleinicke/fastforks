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

// Large stride-1 depthwise kernels from a shared-memory tile: a block = 16 channels x an 8 x 32 output tile, its
// (8 + R - 1) x (32 + R - 1) input pixels loaded once (zero outside the image and past C); a thread = 4 channels x 8
// columns of one output row, each tap row's R weights in registers while the row's inputs stream past them. x, w
// [R, R, C], b and y as `dw`; C % 4 == 0, pixel strides multiples of 4 (8-byte loads). Each input is read from global
// memory about 2.5x (the tile's halo), not R x (TW - 1 + R) / TW times as by per-thread loads.
#define DWS_OH 8
#define DWS_OW 32
#define DWS_TW 8
template <int R>
__device__ __forceinline__ void dws(const __half* __restrict__ x, const __half* __restrict__ w,
                                    const __half* __restrict__ b, __half* __restrict__ y, int H, int W, int C, int P,
                                    int Q, int ph, int pw, int ldx, int ldy, int act) {
    constexpr int IH = DWS_OH + R - 1, IW = DWS_OW + R - 1;
    // tile[row * PITCH + col * 4 + g]: 4 channels each; the 4 spare uint2 per row start consecutive rows 24 banks
    // apart, so a half-warp (4 rows x 4 channel groups) reads 32 distinct banks
    constexpr int PITCH = IW * 4 + 4;
    __shared__ uint2 tile[IH * PITCH];
    const int CV = C / 4, blocks = (C + 15) / 16;
    const int q0 = blockIdx.x * DWS_OW, p0 = blockIdx.y * DWS_OH;
    const int cb = blockIdx.z % blocks, n = blockIdx.z / blocks;
    for (int i = threadIdx.x; i < IH * IW * 4; i += blockDim.x) {
        const int g = i & 3, px = i >> 2, row = px / IW, col = px % IW;
        const int h = p0 - ph + row, ww = q0 - pw + col, c4 = cb * 4 + g;
        uint2 v = make_uint2(0, 0);
        if ((unsigned)h < (unsigned)H && (unsigned)ww < (unsigned)W && c4 < CV)
            v = __ldg(reinterpret_cast<const uint2*>(x + (((long long)n * H + h) * W + ww) * ldx) + c4);
        tile[row * PITCH + col * 4 + g] = v;
    }
    __syncthreads();
    const int cg = threadIdx.x & 3, orow = (threadIdx.x >> 2) & 7, ocol = (threadIdx.x >> 5) * DWS_TW;
    const int c4 = cb * 4 + cg, p = p0 + orow;
    if (c4 >= CV) return;  // after the barrier: the block's last channels past C
    float acc[DWS_TW][4];
    float bb[4];
    if (b) to_float<4>(__ldg(reinterpret_cast<const uint2*>(b) + c4), bb);
    else
#pragma unroll
        for (int k = 0; k < 4; ++k) bb[k] = 0.f;
#pragma unroll
    for (int j = 0; j < DWS_TW; ++j)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[j][k] = bb[k];
    const uint2* wv = reinterpret_cast<const uint2*>(w) + c4;
    for (int r = 0; r < R; ++r) {
        float g[R][4];
#pragma unroll
        for (int s = 0; s < R; ++s) to_float<4>(__ldg(wv + (r * R + s) * CV), g[s]);
        const uint2* trow = tile + (orow + r) * PITCH + cg;
#pragma unroll
        for (int l = 0; l < DWS_TW - 1 + R; ++l) {
            float xv[4];
            to_float<4>(trow[(ocol + l) * 4], xv);
#pragma unroll
            for (int j = 0; j < DWS_TW; ++j) {
                const int s = l - j;
                if (s < 0 || s >= R) continue;  // compile time
#pragma unroll
                for (int k = 0; k < 4; ++k) acc[j][k] = __fmaf_rn(xv[k], g[s][k], acc[j][k]);
            }
        }
    }
    if (p >= P) return;
#pragma unroll
    for (int j = 0; j < DWS_TW; ++j) {
        const int q = q0 + ocol + j;
        if (q >= Q) break;
        __align__(8) __half o[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) o[k] = __float2half(act_f(acc[j][k], act));
        *reinterpret_cast<uint2*>(y + (((long long)n * P + p) * Q + q) * ldy + c4 * 4) = *reinterpret_cast<uint2*>(o);
    }
}

#define DWS(R)                                                                                                             \
    extern "C" __global__ void __launch_bounds__(128) dws_k##R(const __half* x, const __half* w, const __half* b,         \
                                                               __half* y, int H, int W, int C, int P, int Q, int ph,      \
                                                               int pw, int ldx, int ldy, int act) {                       \
        dws<R>(x, w, b, y, H, W, C, P, Q, ph, pw, ldx, ldy, act);                                                          \
    }
DWS(5)
DWS(7)
DWS(15)

// per pixel o: the sum of `part[o]` over each group of G lanes, written by the group's first lane to red[o][group]
template <int TX, int G, int NG>
__device__ __forceinline__ void group_sums(float (&part)[TX], unsigned mask, float (*red)[NG], int cv) {
#pragma unroll
    for (int o = 0; o < TX; ++o) {
#pragma unroll
        for (int m = G / 2; m > 0; m >>= 1) part[o] += __shfl_xor_sync(mask, part[o], m);
        if (cv % G == 0) red[o][cv / G] = part[o];
    }
}

// ConvNeXt block front: 7 x 7 depthwise conv (stride 1, zero padding 3) of C channels + bias, rounded to fp16 (the
// conv's bits: the dw_k7_s1 tap order from the bias), then LayerNorm over the C channels in fp32 (two-pass; weight g,
// bias be, eps) -> packed fp16 y [N, H, W, C]. x [N, H, W, *] with pixel stride ldx, w [7, 7, C], b / g / be [C], all
// fp16. Block (C / 8, rows), rows <= MAX_ROWS at run time, grid (segments / rows, N): one thread = 8 channels of LN_TX
// consecutive pixels of one row, so each input vector is loaded once per tap row (the schedule of raft_flow's
// dwconv7_ln_384); fewer rows per block spread small maps over more blocks.
template <int C, int LN_TX, int MAX_ROWS>
__device__ __forceinline__ void dw7_ln(const __half* __restrict__ x, int ldx, const __half* __restrict__ w,
                                       const __half* __restrict__ b, const __half* __restrict__ g,
                                       const __half* __restrict__ be, float eps, __half* __restrict__ y, int H, int W) {
    constexpr int CV = C / 8;
    // the channel sums: xor shuffles over groups of G lanes (G = the largest power of two <= 32 dividing CV, so a group
    // never straddles rows or a partial last warp), then NG group sums per pixel through shared memory
    constexpr int G = CV % 32 == 0 ? 32 : CV % 16 == 0 ? 16 : CV % 8 == 0 ? 8 : CV % 4 == 0 ? 4 : CV % 2 == 0 ? 2 : 1;
    constexpr int NG = CV / G;
    __shared__ float red[MAX_ROWS][LN_TX][NG];
    __shared__ float stat[MAX_ROWS][LN_TX];
    const int cv = threadIdx.x, ty = threadIdx.y, c0 = cv * 8;
    const int tid = ty * CV + cv, nt = CV * blockDim.y - (tid & ~31);
    const unsigned mask = nt >= 32 ? 0xffffffffu : (1u << nt) - 1u;
    const int spr = (W + LN_TX - 1) / LN_TX;
    const long long seg = (long long)blockIdx.x * blockDim.y + ty;
    const bool live = seg < (long long)H * spr;
    const int row = live ? (int)(seg / spr) : 0, x0 = live ? (int)(seg % spr) * LN_TX : 0;
    x += (long long)blockIdx.y * H * W * ldx;
    y += (long long)blockIdx.y * H * W * C;
    // in a network every block's weights are cold (DRAM): the block fetches all 49 taps into L1 at once (one 128-byte
    // line per thread and step) instead of one tap row per (serial) iteration below
    {
        const char* wb = reinterpret_cast<const char*>(w);
        constexpr int bytes = 49 * C * 2;
        for (int i = tid; i <= bytes / 128; i += CV * blockDim.y)
            asm volatile("prefetch.global.L1 [%0];" ::"l"(wb + min(i * 128, bytes - 2)));
    }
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
        // out-of-bounds taps are selected away, not branched around: a branch per tap held one load in flight at a
        // time (49 serial load latencies); the loads read a clamped in-bounds address instead
#pragma unroll 1
        for (int ky = 0; ky < 7; ++ky) {
            const int iy = row + ky - 3;
            const bool rok = (unsigned)iy < (unsigned)H;
            const __half* xr = x + (long long)(rok ? iy : row) * W * ldx + c0;
            uint4 wh[7];  // fp16, widened at use
#pragma unroll
            for (int kx = 0; kx < 7; ++kx) wh[kx] = __ldg(reinterpret_cast<const uint4*>(w + (ky * 7 + kx) * C + c0));
#pragma unroll
            for (int ix = 0; ix < LN_TX + 6; ++ix) {
                const int gx = x0 + ix - 3;
                const bool ok = rok && (unsigned)gx < (unsigned)W;
                float f[8];
                to_float<8>(__ldg(reinterpret_cast<const uint4*>(xr + (long long)(ok ? gx : x0) * ldx)), f);
#pragma unroll
                for (int kx = 0; kx < 7; ++kx) {
                    const int o = ix - kx;
                    if (o < 0 || o >= LN_TX) continue;  // compile time
                    float wr[8];
                    to_float<8>(wh[kx], wr);
#pragma unroll
                    for (int k = 0; k < 8; ++k) acc[o][k] = ok ? __fmaf_rn(f[k], wr[k], acc[o][k]) : acc[o][k];
                }
            }
        }
    }
    float part[LN_TX];
#pragma unroll
    for (int o = 0; o < LN_TX; ++o) {
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            acc[o][k] = __half2float(__float2half(acc[o][k]));
            s += acc[o][k];
        }
        part[o] = s;
    }
    group_sums<LN_TX, G, NG>(part, mask, red[ty], cv);
    __syncthreads();
    if (cv < LN_TX) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < NG; ++i) s += red[ty][cv][i];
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
        part[o] = s;
    }
    group_sums<LN_TX, G, NG>(part, mask, red[ty], cv);
    __syncthreads();
    if (cv < LN_TX) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < NG; ++i) s += red[ty][cv][i];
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
// One kernel per ConvNeXt width: LN_TX 4, up to 1536 / C rows (192 threads) per block (`dw7_layer_norm` picks the rows)
#define DW7_LN(C)                                                                                                      \
    extern "C" __global__ void __launch_bounds__(192, 3)                                                               \
        dw7_ln_c##C(const __half* x, int ldx, const __half* w, const __half* b, const __half* g, const __half* be,    \
                    float eps, __half* y, int H, int W) {                                                              \
        dw7_ln<C, 4, 1536 / C>(x, ldx, w, b, g, be, eps, y, H, W);                                                     \
    }
DW7_LN(96)
DW7_LN(128)
DW7_LN(192)
DW7_LN(256)
DW7_LN(384)
DW7_LN(512)
DW7_LN(768)
DW7_LN(1024)
DW7_LN(1536)
