// fp16 LayerNorm of 64-wide rows, bit-equal to F.layer_norm (PyTorch's vectorized CUDA kernel, as torch_ln), alone or
// fused with the split of an (H, 64, 3)-interleaved qkv projection and the pairwise rotary encoding of q and k.
#include <cuda_fp16.h>

// SPDX-License-Identifier: BSD-3-Clause
// Reduction order follows PyTorch aten/src/ATen/native/cuda/layer_norm_kernel.cu (as torch_ln): on a 64-row (16 vectors
// of 4 halves) thread t < 16 of the row's 128-thread block folds vector t into a Welford state, the shuffle-down tree
// merges lane l with lane l + d (d = 16 ... 1), then the four warps' states. The states of threads >= 16 are empty and
// merging an empty state is exact, so the result is the tree d = 8, 4, 2, 1 over the 16 vectors: here a half-warp does
// a row. Output gamma * (rstd * (x - mean)) + beta. PyTorch copyright and licence are in THIRD_PARTY_NOTICES.md.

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

// LayerNorm of this lane's 4 values of a 64-row held by 16 consecutive lanes, rounded to fp16 as F.layer_norm.
__device__ __forceinline__ void ln4(const __half x[4], uint2 g4, uint2 b4, float eps, __half y[4]) {
    float3 m{0.f, 0.f, 0.f};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float value = __half2float(x[e]);
        const float delta = value - m.x;
        const float total = m.z + 1.f;
        const float mean = m.x + delta * (1.f / total);
        m = {mean, m.y + delta * (value - mean), total};
    }
#pragma unroll
    for (int distance = 8; distance > 0; distance /= 2) {
        const float3 other{__shfl_down_sync(0xffffffffu, m.x, distance, 16),
                           __shfl_down_sync(0xffffffffu, m.y, distance, 16),
                           __shfl_down_sync(0xffffffffu, m.z, distance, 16)};
        m = merge(m, other);
    }
    const float mean = __shfl_sync(0xffffffffu, m.x, 0, 16);
    const float count = __shfl_sync(0xffffffffu, m.z, 0, 16);
    const float rstd = rsqrtf(__fdiv_rn(__shfl_sync(0xffffffffu, m.y, 0, 16), count) + eps);
    const __half* g = reinterpret_cast<const __half*>(&g4);
    const __half* b = reinterpret_cast<const __half*>(&b4);
#pragma unroll
    for (int e = 0; e < 4; ++e)
        y[e] = __float2half_rn(__half2float(g[e]) * (rstd * (__half2float(x[e]) - mean)) + __half2float(b[e]));
}

__device__ __forceinline__ __half mul_h(__half a, __half b) { return __float2half_rn(__half2float(a) * __half2float(b)); }
__device__ __forceinline__ __half add_h(__half a, __half b) { return __float2half_rn(__half2float(a) + __half2float(b)); }

// t * cos + rotate_half(t) * sin in fp16 PyTorch ops (each rounded): pairs (t0, t1) -> (t0 c0 - t1 s0, t1 c1 + t0 s1).
__device__ __forceinline__ uint2 rope4(const __half t[4], uint2 c4, uint2 s4) {
    const __half* c = reinterpret_cast<const __half*>(&c4);
    const __half* s = reinterpret_cast<const __half*>(&s4);
    uint2 packed;
    __half* o = reinterpret_cast<__half*>(&packed);
#pragma unroll
    for (int e = 0; e < 4; e += 2) {
        o[e] = add_h(mul_h(t[e], c[e]), mul_h(__hneg(t[e + 1]), s[e]));
        o[e + 1] = add_h(mul_h(t[e + 1], c[e + 1]), mul_h(t[e], s[e + 1]));
    }
    return packed;
}

// qkv [rows / heads, heads * 192] (per head (64, 3) interleaved) -> q, k, v [rows, 64] (rows = tokens * heads):
// q = rope(LN_q(q)), k = rope(LN_k(k)), v as is. enc [2, tokens, 64]: cos, sin of each token.
extern "C" __global__ void __launch_bounds__(128) qkv_ln_rope64(const uint2* __restrict__ qkv, const uint2* __restrict__ enc,
    const uint2* __restrict__ gq, const uint2* __restrict__ bq, const uint2* __restrict__ gk, const uint2* __restrict__ bk,
    uint2* __restrict__ q, uint2* __restrict__ k, uint2* __restrict__ v, long long rows, int heads, float eps) {
    const int lane = threadIdx.x % 16;
    const long long block_row = blockIdx.x * (long long)(blockDim.x / 16) + threadIdx.x / 16;
    const bool store = block_row < rows;  // past-the-end rows redo the last row: every lane reaches the shuffles
    const long long row = store ? block_row : rows - 1;
    const uint2* src = qkv + row * 48 + lane * 3;  // 192 halves a row, 12 a lane: 4 x (q, k, v)
    uint2 raw[3] = {src[0], src[1], src[2]};
    const __half* h = reinterpret_cast<const __half*>(raw);
    __half tq[4], tk[4], yq[4], yk[4];
    uint2 pv;
    __half* tv = reinterpret_cast<__half*>(&pv);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        tq[e] = h[3 * e];
        tk[e] = h[3 * e + 1];
        tv[e] = h[3 * e + 2];
    }
    ln4(tq, gq[lane], bq[lane], eps, yq);
    ln4(tk, gk[lane], bk[lane], eps, yk);
    const long long token = row / heads, tokens = rows / heads;
    const uint2 c4 = enc[token * 16 + lane], s4 = enc[(tokens + token) * 16 + lane];
    if (store) {
        q[row * 16 + lane] = rope4(yq, c4, s4);
        k[row * 16 + lane] = rope4(yk, c4, s4);
        v[row * 16 + lane] = pv;
    }
}

// x, y [rows, 64]: y = LN(x) (F.layer_norm bits).
extern "C" __global__ void __launch_bounds__(128) ln64(const uint2* __restrict__ x, const uint2* __restrict__ gamma,
    const uint2* __restrict__ beta, uint2* __restrict__ y, long long rows, float eps) {
    const int lane = threadIdx.x % 16;
    const long long block_row = blockIdx.x * (long long)(blockDim.x / 16) + threadIdx.x / 16;
    const bool store = block_row < rows;
    const long long row = store ? block_row : rows - 1;
    const uint2 x4 = x[row * 16 + lane];
    uint2 packed;
    ln4(reinterpret_cast<const __half*>(&x4), gamma[lane], beta[lane], eps, reinterpret_cast<__half*>(&packed));
    if (store)
        y[row * 16 + lane] = packed;
}
