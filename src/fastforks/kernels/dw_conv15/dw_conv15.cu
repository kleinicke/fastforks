// y = gelu(x * w + bias), a depthwise conv of 15 x 15 taps, stride 1 and "same" padding, of channels-last fp16 on the tensor cores.
// For one channel and one row r of the taps, a tile of the output is a matrix product: rows r, r + 1, ... of the input times a band
// matrix whose column q has the row's taps from line q on; half of it are taps. Sums in fp32.
#include <cuda_fp16.h>
#include <stdint.h>

#include "act.h"
#include "tensor_core.h"

using Hf = __half;

DEVICE uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

constexpr int K = 15, THREADS = 128, ROWS = 32, COLS = 16, CHANNELS = 8;  // a block's outputs; a warp computes two channels
constexpr int HIGH = ROWS + K - 1, WIDE = 32, PITCH = 40;  // of its inputs; rows 20 banks apart: 8 of a matrix load use all banks

// taps [C, K, 2, 16]: a row of the taps, then the same from one value earlier on, so that any two neighbours are one load; zeros around
extern "C" __global__ void __launch_bounds__(THREADS) dw15(const Hf* __restrict__ x, const Hf* __restrict__ taps, const Hf* __restrict__ bias,
                                                           Hf* __restrict__ y, int H, int W, int C) {
    __shared__ __align__(16) Hf tile[CHANNELS][HIGH * PITCH];
    const int tid = threadIdx.x, lane = tid & 31, own = (tid >> 5) * 2, c0 = blockIdx.x * CHANNELS, q0 = blockIdx.y * COLS;
    const int down = (H + ROWS - 1) / ROWS, p0 = blockIdx.z % down * ROWS;
    const int64_t image = (int64_t)(blockIdx.z / down) * H * W * C;
    x += image, y += image;
    for (int i = tid; i < HIGH * WIDE / 2; i += THREADS) {
        const int row = i / (WIDE / 2), column = i % (WIDE / 2) * 2, h = p0 - K / 2 + row;
        uint4 v[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int w = q0 - K / 2 + column + j;
            const bool in = unsigned(h) < unsigned(H) && unsigned(w) < unsigned(W);
            v[j] = in ? *reinterpret_cast<const uint4*>(x + ((int64_t)h * W + w) * C + c0) : uint4{};
        }
        const uint32_t a[4] = {v[0].x, v[0].y, v[0].z, v[0].w}, b[4] = {v[1].x, v[1].y, v[1].z, v[1].w};
#pragma unroll
        for (int c = 0; c < CHANNELS; ++c)
            *reinterpret_cast<uint32_t*>(tile[c] + row * PITCH + column) =
                c & 1 ? (a[c >> 1] >> 16) | (b[c >> 1] & 0xffff0000u) : (a[c >> 1] & 0xffffu) | (b[c >> 1] << 16);
    }
    __syncthreads();
    float sum[2][2][2][4] = {};  // by channel, 16 rows, 8 columns: rows lane / 4 and 8 below, columns 2 (lane % 4) + {0, 1}
#pragma unroll
    for (int c = 0; c < 2; ++c)
        for (int r = 0; r < K; ++r) {
            const uint32_t* w = reinterpret_cast<const uint32_t*>(taps) + ((c0 + own + c) * K + r) * 16;
            uint32_t band[5];  // the taps from s on: lines 2 (lane % 4) + 8 i of column lane / 4 + 8
#pragma unroll
            for (int i = 0; i < 5; ++i) {
                const int s = 2 * (lane & 3) - (lane >> 2) + 8 * (i - 1);
                band[i] = unsigned(s + 1) <= K ? w[(s & 1) * 8 + (s + (s & 1)) / 2] : 0;
            }
#pragma unroll
            for (int k = 0; k < 2; ++k)
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    uint32_t a[4];
                    const Hf* at = tile[own + c] + (m * 16 + (lane & 15) + r) * PITCH + (k * 2 + (lane >> 4)) * 8;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(smem_u32(at)));
                    mma16816(sum[c][m][0], a, band[1 + 2 * k], band[2 + 2 * k]);
                    mma16816(sum[c][m][1], a, band[2 * k], band[1 + 2 * k]);
                }
        }
    __syncthreads();
    Hf* out = tile[0];  // [ROWS, COLS, CHANNELS]
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const float add = __half2float(bias[c0 + own + c]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float (&v)[4] = sum[c][i >> 1][i & 1];
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] += add;
            activate(v, 5);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int row = (i >> 1) * 16 + (lane >> 2) + (j >> 1) * 8, column = (i & 1) * 8 + 2 * (lane & 3) + (j & 1);
                out[(row * COLS + column) * CHANNELS + own + c] = __float2half_rn(v[j]);
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = tid; i < ROWS * COLS; i += THREADS) {
        const int p = p0 + i / COLS, q = q0 + i % COLS;
        if (p < H && q < W) *reinterpret_cast<uint4*>(y + ((int64_t)p * W + q) * C + c0) = reinterpret_cast<const uint4*>(out)[i];
    }
}
