// C-FoundationStereo-S disparity transformer ('standard' layout: d_model 28, 4 heads of 7, FFN 28, GELU), the parts
// around `flash_hacc.attention`: tao_qkv (q|k|v projections into the padded heads) and tao_post (out_proj + residual
// + LN1 + FFN + residual + LN2). fp16 storage, fp32 math, fp16 rounding where torch's fp16 path rounds.
// One thread per token, the layer's weights by value: constant operands of the multiply-adds, no loads.
#include <cuda_fp16.h>

#define TC 28
#define TOKENS(t, T) \
    for (long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x; t < (T); t += (long long)gridDim.x * blockDim.x)

struct Qkv { float w[3 * TC][TC], b[3 * TC]; };
struct Post { float wo[TC][TC], bo[TC], g1[TC], n1[TC], w1[TC][TC], b1[TC], w2[TC][TC], b2[TC], g2[TC], n2[TC]; };

__device__ __forceinline__ float gelu(float v) { return 0.5f * v * (1.f + erff(v * 0.70710678118654752f)); }  // nn.GELU
__device__ __forceinline__ float r16(float v) { return __half2float(__float2half(v)); }   // fp16 rounding point

__device__ __forceinline__ float dot(const float* w, const float* x) {
    float acc = 0.f;
#pragma unroll
    for (int c = 0; c < TC; ++c) acc += w[c] * x[c];
    return acc;
}

union Half4 {
    uint2 u;
    __half h[4];
};

__device__ __forceinline__ void load4(const __half* p, float* x) {
    Half4 v;
    v.u = *reinterpret_cast<const uint2*>(p);
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = __half2float(v.h[i]);
}

__device__ __forceinline__ void store4(__half* p, const float* x) {
    Half4 v;
#pragma unroll
    for (int i = 0; i < 4; ++i) v.h[i] = __float2half(x[i]);
    *reinterpret_cast<uint2*>(p) = v.u;
}

__device__ __forceinline__ void load(const __half* p, float* x) {
#pragma unroll
    for (int i = 0; i < TC; i += 4) load4(p + i, x + i);
}

__device__ __forceinline__ void layer_norm(float* x, const float* g, const float* b) {  // eps 1e-5
    float sum = 0.f, var = 0.f;
#pragma unroll
    for (int c = 0; c < TC; ++c) sum += x[c];
    const float mean = sum * (1.f / TC);
#pragma unroll
    for (int c = 0; c < TC; ++c) var += (x[c] - mean) * (x[c] - mean);
    const float r = rsqrtf(var * (1.f / TC) + 1e-5f);
#pragma unroll
    for (int c = 0; c < TC; ++c) x[c] = (x[c] - mean) * r * g[c] + b[c];
}

// q|k|v = x W^T + b, x (T, 28) fp16. TAO views q / k / v (N, L, 28) as (N, 4, L, 7) without a transpose: 7 channels are
// one position of one head, so a token's four sevens, padded to eights, are consecutive in the (N, 4, L, 8) output.
extern "C" __global__ void __launch_bounds__(128) tao_qkv(const __half* __restrict__ x, long long T, __half* q, __half* k,
                                                          __half* v, const Qkv p) {
    __half* const outs[3] = {q, k, v};
    TOKENS(t, T) {
        float in[TC];
        load(x + t * TC, in);
#pragma unroll
        for (int m = 0; m < 3; ++m)
#pragma unroll
            for (int u = 0; u < TC / 7; ++u) {
                float a[8] = {};
#pragma unroll
                for (int c = 0; c < 7; ++c) a[c] = dot(p.w[(m * 4 + u) * 7 + c], in) + p.b[(m * 4 + u) * 7 + c];
                store4(outs[m] + (t * 4 + u) * 8, a);
                store4(outs[m] + (t * 4 + u) * 8 + 4, a + 4);
            }
    }
}

// x = LN2(y + W2 gelu(W1 y + b1) + b2), y = LN1(x + Wo o + bo); o = attention output, padded and laid out (N, L, 4, 8).
// In place on x (N, L, 28), T = N L.
extern "C" __global__ void __launch_bounds__(128) tao_post(const __half* __restrict__ o, __half* x, long long T, int L,
                                                           const Post p) {
    TOKENS(t, T) {
        const long long n = t / L;
        const int l = (int)(t - n * L);
        float a[TC + 1], y[TC], h[TC];  // a: one more for the last head's padding
#pragma unroll
        for (int u = 0; u < TC / 7; ++u) {
            const int f = l * 4 + u;  // head f / L, position f % L: see tao_qkv
            const __half* r = o + ((n * L + f % L) * 4 + f / L) * 8;
            load4(r, a + u * 7);
            load4(r + 4, a + u * 7 + 4);
        }
        load(x + t * TC, y);
#pragma unroll
        for (int c = 0; c < TC; ++c) y[c] = r16(r16(dot(p.wo[c], a) + p.bo[c]) + y[c]);
        layer_norm(y, p.g1, p.n1);
#pragma unroll
        for (int c = 0; c < TC; ++c) y[c] = r16(y[c]);
#pragma unroll
        for (int c = 0; c < TC; ++c) h[c] = r16(gelu(r16(dot(p.w1[c], y) + p.b1[c])));
#pragma unroll
        for (int c = 0; c < TC; ++c) a[c] = r16(r16(dot(p.w2[c], h) + p.b2[c]) + y[c]);
        layer_norm(a, p.g2, p.n2);
#pragma unroll
        for (int c = 0; c < TC; c += 4) store4(x + t * TC + c, a + c);
    }
}
