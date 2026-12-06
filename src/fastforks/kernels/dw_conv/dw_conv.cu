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
