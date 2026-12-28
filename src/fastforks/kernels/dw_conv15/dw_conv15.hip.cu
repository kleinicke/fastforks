// `dw_conv15.cu` for AMD GPUs, on the matrix instructions of RDNA 3 (`../hip/wmma.h`): for one channel and one row r of the taps, 16 x
// 16 outputs are rows r, r + 1, ... of the input, 32 values each, times a band matrix whose column q has the row's taps from line
// q on.
#include "wmma.h"

#include "act.h"

using Hf = __half;

constexpr int K = 15, WAVES = 4, THREADS = 32 * WAVES, ROWS = 32, COLS = 16, CHANNELS = 8;  // a block's outputs; a wave has two channels
constexpr int HIGH = ROWS + K - 1, WIDE = 32;                                               // of its inputs
typedef _Float16 Words16 __attribute__((vector_size(32), aligned(4)));

// taps [C, K, 2, 48]: a row of the taps behind 16 zeros, then behind 17, so that a load from any lane's start is one of whole words
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(THREADS, THREADS))) void dw15(const Hf* x, const Hf* taps, const Hf* bias, Hf* y,
                                                                                               int H, int W, int C) {
    __shared__ __align__(16) Hf tile[CHANNELS][HIGH][WIDE];
    const int tid = threadIdx.x, lane = tid & 15, own = (tid >> 5) * 2, c0 = blockIdx.x * CHANNELS, q0 = blockIdx.y * COLS;
    const int down = (H + ROWS - 1) / ROWS, p0 = blockIdx.z % down * ROWS;
    const int64_t image = (int64_t)(blockIdx.z / down) * H * W * C;
    x += image, y += image;
    for (int i = tid; i < HIGH * WIDE; i += THREADS) {
        const int row = i / WIDE, column = i % WIDE, h = p0 - K / 2 + row, w = q0 - K / 2 + column;
        const bool in = unsigned(h) < unsigned(H) && unsigned(w) < unsigned(W);
        const Aligned8 v = *(GLOBAL Aligned8*)((Global)x + (in ? ((int64_t)h * W + w) * C + c0 : 0));
#pragma unroll
        for (int c = 0; c < CHANNELS; ++c) *(SHARED _Float16*)(SHARED char*)&tile[c][row][column] = in ? v[c] : (_Float16)0;
    }
    __syncthreads();
    Float8 sum[2][2] = {};  // by channel and 16 rows: column `lane`, rows 2 e + upper()
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const Global from = (Global)taps + (int64_t)(c0 + own + c) * K * 96 + (lane & 1) * 48 + 16 - lane + (lane & 1);
        for (int r = 0; r < K; ++r)
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const Half16 band = *(GLOBAL Words16*)(from + r * 96 + k * 16);
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    const Half16 a = *(SHARED Aligned16*)(SHARED char*)&tile[own + c][m * 16 + lane + r][k * 16];
                    sum[c][m] = multiply(a, band, sum[c][m]);
                }
            }
    }
    __syncthreads();
    Hf* out = &tile[0][0][0];  // [ROWS, COLS, CHANNELS]
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const float add = __half2float(bias[c0 + own + c]);
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                float v[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = sum[c][m][half * 4 + j] + add;
                activate(v, 5);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int row = m * 16 + 2 * (half * 4 + j) + (upper() ? 1 : 0);
                    *(SHARED _Float16*)(SHARED char*)&out[(row * COLS + lane) * CHANNELS + own + c] = (_Float16)v[j];
                }
            }
    }
    __syncthreads();
#pragma unroll
    for (int i = tid; i < ROWS * COLS; i += THREADS) {
        const int p = p0 + i / COLS, q = q0 + i % COLS;
        if (p < H && q < W) *(Aligned8*)(y + ((int64_t)p * W + q) * C + c0) = *(SHARED Aligned8*)(SHARED char*)&out[i * CHANNELS];
    }
}
