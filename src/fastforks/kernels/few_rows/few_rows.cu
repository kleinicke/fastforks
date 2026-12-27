// A linear layer on a few float32 rows with float16 weights (FastForks): y[s][n] = sum_k x[s][k] w[n][k] + b[n].
// Such a product takes the time to read its weights. They are read once, as fp16, for up to 32 rows; products and sums
// are fp32, so that only the weights are rounded. A warp computes one output column.
#include <cuda_fp16.h>
#include <stdint.h>

constexpr int WARPS = 4, ROWS = 32;

extern "C" __global__ void few_rows(const float* __restrict__ x, const __half* __restrict__ w,
                                    const float* __restrict__ b, float* __restrict__ y, int rows, int k, int n) {
    const int lane = threadIdx.x & 31, col = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (col >= n) return;
    const float4* wr = reinterpret_cast<const float4*>(w + int64_t(col) * k);  // 8 weights each
    float sum[ROWS];
#pragma unroll
    for (int s = 0; s < ROWS; ++s) sum[s] = 0.f;
    for (int i = lane; i < k / 8; i += 32) {
        const float4 v = wr[i];
        const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        const float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
        const float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
#pragma unroll
        for (int s = 0; s < ROWS; ++s) {
            if (s >= rows) break;
            const float4* xs = reinterpret_cast<const float4*>(x + s * k) + 2 * i;
            const float4 p = xs[0], q = xs[1];
            sum[s] += p.x * w0.x + p.y * w0.y + p.z * w1.x + p.w * w1.y;
            sum[s] += q.x * w2.x + q.y * w2.y + q.z * w3.x + q.w * w3.y;
        }
    }
#pragma unroll
    for (int s = 0; s < ROWS; ++s) {
        if (s >= rows) break;
        float t = sum[s];
#pragma unroll
        for (int bit = 1; bit < 32; bit *= 2) t += __shfl_xor_sync(0xffffffffu, t, bit);
        if (lane == 0) y[int64_t(s) * n + col] = t + (b ? b[col] : 0.f);
    }
}
