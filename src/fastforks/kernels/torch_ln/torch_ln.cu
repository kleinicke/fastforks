// fp16 row LayerNorm, bit-equal to PyTorch's vectorized CUDA kernel (F.layer_norm of aligned fp16 rows), one warp a row.
#include <cuda_fp16.h>

// SPDX-License-Identifier: BSD-3-Clause
// Reduction order follows PyTorch aten/src/ATen/native/cuda/layer_norm_kernel.cu (as sr_norm's torch kernels): one
// block of 128 threads a row; thread t folds the 4-half vectors t, t + 128, ... into a Welford state, then a
// shuffle-down tree per warp and the tree (w0 + w2, w1 + w3), then the pair. Output gamma * (rstd * (x - mean)) + beta.
// PyTorch copyright and licence are reproduced in THIRD_PARTY_NOTICES.md.
//
// Here one warp does a row: lane l plays the four threads l + 32 j (j < 4) with their states side by side, keeps the
// row in registers (one read instead of two) and merges the four warps' states in registers (no shared memory).
// K = vectors per thread (C <= 512 K). float3 = mean, sum of squared deviations, count.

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

// J > 0 (C % 128 == 0, C = 512 (K - 1) + 128 J): thread j-group j < J has K vectors, the others K - 1, the same in every
// lane, so every Welford and merge count is a compile-time constant and the divisions fold (same values as at run time).
// J == 0: any C % 4 == 0, counts at run time.
template <int K, int J>
__device__ __forceinline__ void torch_ln(const uint2* __restrict__ x, const uint2* __restrict__ gamma,
                                         const uint2* __restrict__ beta, uint2* __restrict__ y, long long rows, int vectors,
                                         float eps) {
    const int lane = threadIdx.x % 32;
    const long long row = blockIdx.x * (long long)(blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows)
        return;
    const uint2* xr = x + row * vectors;
    uint2 v[4][K];
    float3 m[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int k = 0; k < K; ++k) {
            const int i = lane + 32 * j + 128 * k;
            const bool valid = J ? (k < K - 1 || j < J) : i < vectors;
            v[j][k] = valid ? xr[i] : uint2{0u, 0u};
        }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        m[j] = {0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < K; ++k) {
            if (J ? (k == K - 1 && j >= J) : lane + 32 * j + 128 * k >= vectors)
                break;
            const __half* p = reinterpret_cast<const __half*>(&v[j][k]);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float value = __half2float(p[e]);
                const float delta = value - m[j].x;
                const float total = m[j].z + 1.f;
                const float mean = m[j].x + delta * (1.f / total);
                m[j] = {mean, m[j].y + delta * (value - mean), total};
            }
        }
    }
#pragma unroll
    for (int distance = 16; distance > 0; distance /= 2)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float3 other{__shfl_down_sync(0xffffffffu, m[j].x, distance),
                               __shfl_down_sync(0xffffffffu, m[j].y, distance),
                               J ? m[j].z : __shfl_down_sync(0xffffffffu, m[j].z, distance)};
            m[j] = merge(m[j], other);
        }
    float3 total = merge(merge(m[0], m[2]), merge(m[1], m[3]));  // lane 0 holds the row's moments
    const float mean = __shfl_sync(0xffffffffu, total.x, 0);
    const float count = J ? total.z : __shfl_sync(0xffffffffu, total.z, 0);
    const float rstd = rsqrtf(__fdiv_rn(__shfl_sync(0xffffffffu, total.y, 0), count) + eps);
    uint2* yr = y + row * vectors;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int k = 0; k < K; ++k) {
            const int i = lane + 32 * j + 128 * k;
            if (J ? (k == K - 1 && j >= J) : i >= vectors)
                continue;
            const uint2 g4 = gamma[i], b4 = beta[i];
            const __half* xv = reinterpret_cast<const __half*>(&v[j][k]);
            const __half* g = reinterpret_cast<const __half*>(&g4);
            const __half* b = reinterpret_cast<const __half*>(&b4);
            uint2 packed;
            __half* o = reinterpret_cast<__half*>(&packed);
#pragma unroll
            for (int e = 0; e < 4; ++e)
                o[e] = __float2half_rn(__half2float(g[e]) * (rstd * (__half2float(xv[e]) - mean)) + __half2float(b[e]));
            yr[i] = packed;
        }
}

#define TORCH_LN(K)                                                                                        \
    extern "C" __global__ void __launch_bounds__(128) torch_ln_j0_k##K(const uint2* x, const uint2* gamma, \
        const uint2* beta, uint2* y, long long rows, int vectors, float eps) {                             \
        torch_ln<K, 0>(x, gamma, beta, y, rows, vectors, eps);                                             \
    }                                                                                                      \
    extern "C" __global__ void __launch_bounds__(128) torch_ln_j1_k##K(const uint2* x, const uint2* gamma, \
        const uint2* beta, uint2* y, long long rows, int vectors, float eps) {                             \
        torch_ln<K, 1>(x, gamma, beta, y, rows, vectors, eps);                                             \
    }                                                                                                      \
    extern "C" __global__ void __launch_bounds__(128) torch_ln_j2_k##K(const uint2* x, const uint2* gamma, \
        const uint2* beta, uint2* y, long long rows, int vectors, float eps) {                             \
        torch_ln<K, 2>(x, gamma, beta, y, rows, vectors, eps);                                             \
    }                                                                                                      \
    extern "C" __global__ void __launch_bounds__(128) torch_ln_j3_k##K(const uint2* x, const uint2* gamma, \
        const uint2* beta, uint2* y, long long rows, int vectors, float eps) {                             \
        torch_ln<K, 3>(x, gamma, beta, y, rows, vectors, eps);                                             \
    }                                                                                                      \
    extern "C" __global__ void __launch_bounds__(128) torch_ln_j4_k##K(const uint2* x, const uint2* gamma, \
        const uint2* beta, uint2* y, long long rows, int vectors, float eps) {                             \
        torch_ln<K, 4>(x, gamma, beta, y, rows, vectors, eps);                                             \
    }
TORCH_LN(1)
TORCH_LN(2)
TORCH_LN(3)
TORCH_LN(4)
TORCH_LN(5)
TORCH_LN(6)
TORCH_LN(7)
TORCH_LN(8)
