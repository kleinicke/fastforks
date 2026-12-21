// LightGlue's packed matcher (fastforks.shared.lightglue.batched, float16 GEMM operands): the elementwise steps between
// its GEMMs in one pass each, in the bits of the PyTorch ops they replace.
#include <cuda_fp16.h>

// t * cos + rotate_half(t) * sin, each op rounded in float32 as PyTorch's eager ops (no fused multiply-add), then
// rounded to float16: pairs (t0, t1) -> (t0 c0 - t1 s0, t1 c1 + t0 s1).
__device__ __forceinline__ uint2 rope4(const float t[4], const float c[4], const float s[4]) {
    uint2 packed;
    __half* o = reinterpret_cast<__half*>(&packed);
#pragma unroll
    for (int e = 0; e < 4; e += 2) {
        o[e] = __float2half_rn(__fadd_rn(__fmul_rn(t[e], c[e]), __fmul_rn(-t[e + 1], s[e])));
        o[e + 1] = __float2half_rn(__fadd_rn(__fmul_rn(t[e + 1], c[e + 1]), __fmul_rn(t[e], s[e + 1])));
    }
    return packed;
}

// qkv [tokens, heads * 192] float32 (Wqkv's product without its bias, per head (64, 3) interleaved), bias
// [heads * 192], cos / sin [tokens, 64] float32 -> q, k, v [tokens * heads, 64] float16: qkv + bias (rounded as the
// GEMM's bias epilogue on its float32 accumulator), q, k rotated, v rounded. A half-warp a row (token, head); lane l
// holds elements 4 l ... 4 l + 3 of q, k and v (12 floats).
extern "C" __global__ void __launch_bounds__(128) qkv_rope64_f32(const float4* __restrict__ qkv,
    const float4* __restrict__ bias, const float4* __restrict__ cosine, const float4* __restrict__ sine,
    uint2* __restrict__ q, uint2* __restrict__ k, uint2* __restrict__ v, long long rows, int heads) {
    const int lane = threadIdx.x % 16;
    const long long row = blockIdx.x * (long long)(blockDim.x / 16) + threadIdx.x / 16;
    if (row >= rows)
        return;
    const float4* src = qkv + row * 48 + lane * 3;
    const float4* add = bias + (row % heads) * 48 + lane * 3;
    float4 raw[3] = {src[0], src[1], src[2]};
    const float4 b[3] = {add[0], add[1], add[2]};
    float* f = reinterpret_cast<float*>(raw);
    const float* fb = reinterpret_cast<const float*>(b);
#pragma unroll
    for (int e = 0; e < 12; ++e)
        f[e] = __fadd_rn(f[e], fb[e]);
    const long long token = row / heads;
    const float4 c4 = cosine[token * 16 + lane], s4 = sine[token * 16 + lane];
    float tq[4], tk[4];
    uint2 pv;
    __half* hv = reinterpret_cast<__half*>(&pv);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        tq[e] = f[3 * e];
        tk[e] = f[3 * e + 1];
        hv[e] = __float2half_rn(f[3 * e + 2]);
    }
    q[row * 16 + lane] = rope4(tq, &c4.x, &s4.x);
    k[row * 16 + lane] = rope4(tk, &c4.x, &s4.x);
    v[row * 16 + lane] = pv;
}

// SPDX-License-Identifier: BSD-3-Clause
// LayerNorm reduction order follows PyTorch aten/src/ATen/native/cuda/layer_norm_kernel.cu (vectorized kernel, as
// torch_ln): one block of 128 threads a row of 512 floats, thread t folds the 4-float vector t into a Welford state,
// then a shuffle-down tree per warp and the tree (w0 + w2, w1 + w3), then the pair. Output gamma * (rstd * (x - mean))
// + beta. PyTorch copyright and licence are reproduced in THIRD_PARTY_NOTICES.md. Here one warp does a row: lane l plays
// the four threads l + 32 j with their states side by side. float3 = mean, sum of squared deviations, count.
__device__ __forceinline__ float3 merge(float3 left, float3 right) {
    const float count = left.z + right.z;
    if (count == 0.f)
        return {0.f, 0.f, 0.f};
    const float inverse = 1.f / count;
    const float right_fraction = right.z * inverse;
    const float left_fraction = left.z * inverse;
    const float delta = left.x - right.x;
    return {right_fraction * right.x + left_fraction * left.x, right.y + left.y + delta * delta * right.z * left_fraction,
            count};
}

// PyTorch's exact GELU (`approximate="none"`) in float32.
__device__ __forceinline__ float gelu(float x) { return x * 0.5f * (1.f + erff(x * 0.70710678118654752440f)); }

// h [rows, 512] float32 (the FFN's first product without its bias) -> y [rows, 512] float16 =
// gelu(layer_norm(h + hbias, gamma, beta, eps)), each step in float32 as the bias epilogue, F.layer_norm and F.gelu,
// then rounded (LightGlue's FFN middle: Linear, LayerNorm, GELU, then the float16 GEMM).
extern "C" __global__ void __launch_bounds__(128) ln_gelu512_f32(const float4* __restrict__ h,
    const float4* __restrict__ hbias, const float4* __restrict__ gamma, const float4* __restrict__ beta,
    uint2* __restrict__ y, long long rows, float eps) {
    const int lane = threadIdx.x % 32;
    const long long row = blockIdx.x * (long long)(blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows)
        return;
    float4 v[4];
    float3 m[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = h[row * 128 + lane + 32 * j];
        const float4 hb = hbias[lane + 32 * j];
        v[j] = {__fadd_rn(v[j].x, hb.x), __fadd_rn(v[j].y, hb.y), __fadd_rn(v[j].z, hb.z), __fadd_rn(v[j].w, hb.w)};
        m[j] = {0.f, 0.f, 0.f};
        const float* p = &v[j].x;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float value = p[e];
            const float delta = value - m[j].x;
            const float total = m[j].z + 1.f;
            const float mean = m[j].x + delta * (1.f / total);
            m[j] = {mean, m[j].y + delta * (value - mean), total};
        }
    }
#pragma unroll
    for (int distance = 16; distance > 0; distance /= 2)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float3 other{__shfl_down_sync(0xffffffffu, m[j].x, distance),
                               __shfl_down_sync(0xffffffffu, m[j].y, distance), m[j].z};
            m[j] = merge(m[j], other);
        }
    const float3 total = merge(merge(m[0], m[2]), merge(m[1], m[3]));  // lane 0 holds the row's moments
    const float mean = __shfl_sync(0xffffffffu, total.x, 0);
    const float rstd = rsqrtf(__fdiv_rn(__shfl_sync(0xffffffffu, total.y, 0), total.z) + eps);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = lane + 32 * j;
        const float4 g4 = gamma[i], b4 = beta[i];
        const float* x = &v[j].x;
        const float* g = &g4.x;
        const float* b = &b4.x;
        uint2 packed;
        __half* o = reinterpret_cast<__half*>(&packed);
#pragma unroll
        for (int e = 0; e < 4; ++e)
            o[e] = __float2half_rn(gelu(g[e] * (rstd * (x[e] - mean)) + b[e]));
        y[row * 128 + i] = packed;
    }
}

// x [rows, C] float32 += y [rows, C] float32 (a product without its bias) + ybias [C], rounded as the GEMM's bias
// epilogue and then the add; shadow [rows, 2 C] float16: its first C columns = x rounded (the residual stream and its
// float16 copy, the next GEMM's operand). vectors = C / 4; one thread a vector of 4.
extern "C" __global__ void __launch_bounds__(256) residual_shadow_f32(float4* __restrict__ x,
    const float4* __restrict__ y, const float4* __restrict__ ybias, uint2* __restrict__ shadow, long long rows,
    int vectors) {
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= rows * vectors)
        return;
    const long long row = i / vectors;
    const int col = (int)(i - row * vectors);
    float4 a = x[i];
    const float4 b = y[i], c = ybias[col];
    a.x = __fadd_rn(a.x, __fadd_rn(b.x, c.x));
    a.y = __fadd_rn(a.y, __fadd_rn(b.y, c.y));
    a.z = __fadd_rn(a.z, __fadd_rn(b.z, c.z));
    a.w = __fadd_rn(a.w, __fadd_rn(b.w, c.w));
    x[i] = a;
    uint2 packed;
    __half* o = reinterpret_cast<__half*>(&packed);
    o[0] = __float2half_rn(a.x);
    o[1] = __float2half_rn(a.y);
    o[2] = __float2half_rn(a.z);
    o[3] = __float2half_rn(a.w);
    shadow[row * 2 * vectors + col] = packed;
}
