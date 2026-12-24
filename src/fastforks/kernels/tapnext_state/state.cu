#include <cuda_fp16.h>
#include <stdint.h>
#include "tensor_core.h"

__device__ __forceinline__ float conv4(const float* w, int channels, int c, float x0, float x1, float x2, float x3) {
    float v = __fadd_rn(0.f, __fmul_rn(w[c], x0));
    v = __fadd_rn(v, __fmul_rn(w[channels + c], x1));
    v = __fadd_rn(v, __fmul_rn(w[2 * channels + c], x2));
    return __fadd_rn(v, __fmul_rn(w[3 * channels + c], x3));
}

// The ring preserves the half projection outputs. Widen them before the convolution,
// read the oldest frame before replacing it, and preserve the Float32 sum order.
extern "C" __global__ void history_update(
        const half* x, const float* w, const float* bias, const int64_t* order, half* history,
        float* conv, int64_t count, int channels) {
    half* oldest = history + order[0] * count;
    const half* middle = history + order[1] * count;
    const half* newest = history + order[2] * count;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += int64_t(gridDim.x) * blockDim.x) {
        int c = i % channels;
        half current = x[i];
        float v = conv4(w, channels, c, __half2float(oldest[i]), __half2float(middle[i]),
                        __half2float(newest[i]), __half2float(current));
        conv[i] = __fadd_rn(bias[c], v);
        oldest[i] = current;
    }
}

extern "C" __global__ void history_eager(
        const half* x, const float* w, const float* bias, const half* history,
        half* next_history, float* conv, int64_t count, int channels) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += int64_t(gridDim.x) * blockDim.x) {
        int c = i % channels;
        half zero = __float2half_rn(0.f);
        half x0 = history ? history[i] : zero;
        half x1 = history ? history[count + i] : zero;
        half x2 = history ? history[2 * count + i] : zero;
        half x3 = x[i];
        conv[i] = __fadd_rn(bias[c], conv4(w, channels, c, __half2float(x0), __half2float(x1),
                                         __half2float(x2), __half2float(x3)));
        next_history[i] = x1;
        next_history[count + i] = x2;
        next_history[2 * count + i] = x3;
    }
}

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

constexpr int D = 64, ROWS = 64;  // channels of a head and rows of a block

// A row's 8 halves, on shared-memory banks that no other of 8 neighbouring rows uses
__device__ __forceinline__ uint4* chunk(half* tile, int row, int k) {
    return reinterpret_cast<uint4*>(tile + row * D) + (k ^ (row & 7));
}

__device__ __forceinline__ void load4(uint32_t (&r)[4], half* tile, int row, int k) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(uint32_t(__cvta_generic_to_shared(chunk(tile, row, k)))));
}

// The RG-LRU's step on `rows` tokens. The logits of its input gate and its decay are block-diagonal products of `conv`:
// weight [heads, 2 D, D] and bias [heads, 2 D], the input gate's rows first. A block takes D channels of ROWS tokens.
extern "C" __global__ void recurrent_update(
        const half* y, const float* conv, const half* weight, const float* bias, const float* a_param, const bool* first,
        const float* h, float* next_h, half* output, int rows, int heads) {
    __shared__ __align__(16) half ws[2 * D * D], xs[ROWS * D];
    const int head = blockIdx.y, row0 = blockIdx.x * ROWS, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int64_t channels = heads * D;
    const bool initial = !h || (first && *first);
    for (int i = threadIdx.x; i < 2 * D * D / 8; i += blockDim.x)
        *chunk(ws, i / 8, i % 8) = reinterpret_cast<const uint4*>(weight + head * 2 * D * D)[i];
    for (int i = threadIdx.x; i < ROWS * D / 8; i += blockDim.x) {
        const float* v = conv + min(row0 + i / 8, rows - 1) * channels + head * D + i % 8 * 8;
        half2* to = reinterpret_cast<half2*>(chunk(xs, i / 8, i % 8));
#pragma unroll
        for (int k = 0; k < 4; ++k) to[k] = __floats2half2_rn(v[2 * k], v[2 * k + 1]);
    }
    __syncthreads();
    uint32_t a[4][4];
#pragma unroll
    for (int k = 0; k < 4; ++k) load4(a[k], xs, warp * 16 + (lane & 15), 2 * k + (lane >> 4));
#pragma unroll
    for (int n = 0; n < D; n += 8) {
        float logits[2][4] = {};  // of the input gate, the decay
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t b[4];
            load4(b, ws, k / 2 * D + n + (lane & 7), k % 2 * 4 + (lane >> 3));
            mma16816(logits[k / 2], a[k % 2 * 2], b[0], b[1]);
            mma16816(logits[k / 2], a[k % 2 * 2 + 1], b[2], b[3]);
        }
        const int c = head * D + n + 2 * (lane & 3);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = row0 + warp * 16 + lane / 4 + 8 * r;
            if (row >= rows) continue;
            const int64_t i = row * channels + c;
            const float2 x = *reinterpret_cast<const float2*>(conv + i);
            const float2 last = h ? *reinterpret_cast<const float2*>(h + i) : make_float2(0.f, 0.f);
            const float2 scale = __half22float2(*reinterpret_cast<const half2*>(y + i));
            auto step = [&](int k, float value, float previous) {
                const float* offset = bias + head * 2 * D + n + 2 * (lane & 3) + k;
                const float log_a = -8.0f * sigmoid(logits[1][2 * r + k] + offset[D]) * a_param[c + k];
                const float gain = initial ? 1.0f : sqrtf(1.0f - expf(2.0f * log_a));
                return previous * expf(log_a) + value * sigmoid(logits[0][2 * r + k] + offset[0]) * gain;
            };
            const float2 next = make_float2(step(0, x.x, last.x), step(1, x.y, last.y));
            *reinterpret_cast<float2*>(next_h + i) = next;
            *reinterpret_cast<half2*>(output + i) = __floats2half2_rn(next.x * scale.x, next.y * scale.y);
        }
    }
}
