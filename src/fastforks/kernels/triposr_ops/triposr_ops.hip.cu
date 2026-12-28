// `triposr_ops.cu` for AMD GPUs, on the matrix instructions of RDNA 3 (`../hip/wmma.h`): a wave runs 16 MT grid points, a lane one of
// each tile. H'^T = W H^T gives a lane 8 of its point's 16 values of a tile, and with the opposite lane's the operand of the next
// layer. The weights of 8 layers are all the shared memory that a block can have (64 KB), so the biases stay in global memory.
// RX 7900 XTX, 256^3 points: 21.7 ms; 16 or 48 points per wave 32.7 and 22.1, 256 threads per block 25.2.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "wmma.h"

constexpr int D = 64, KT = D / 16;  // the decoder's width, its tiles
constexpr int LAYERS = 8;           // the most hidden layers
constexpr int MT = 2;               // tiles of 16 points per wave
constexpr int THREADS = 512;

DEVICE float r16(float v) { return (float)(_Float16)v; }
DEVICE _Float16 silu(float v) { return (_Float16)(v * __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(-1.44269504f * v))); }

// The lower lanes have the values 0-7 of a tile, the upper ones 8-15: all 16 in both.
DEVICE Half16 halves(Half8 own) {
    typedef unsigned Uint4 __attribute__((vector_size(16)));
    Uint4 other = __builtin_bit_cast(Uint4, own);
#pragma unroll
    for (int i = 0; i < 4; ++i) other[i] = opposite(other[i]);
    const Half8 got = __builtin_bit_cast(Half8, other), low = in_upper(got, own), high = in_upper(own, got);
    return __builtin_shufflevector(low, high, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}

// xy, xz, yz: [r, r, 64] fp32 first-layer maps (xy with the bias); w: the hidden weights [layers, 64, 64]; bias: [layers, 64] fp32;
// wl: [64] fp32 density row; bl: [1] fp32; out: [r, r, r] fp32. The roundings are `triposr_ops.cu`'s.
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(THREADS, THREADS))) void grid_mlp(
    const float* xy, const float* xz, const float* yz, const __half* w, const float* bias, const float* wl, const float* bl, float* out,
    int r, int layers, long long total) {
    __shared__ __align__(16) __half smem[LAYERS * D * D];
    typedef float Float4 __attribute__((vector_size(16), aligned(16)));
    typedef GLOBAL Float4* Four;
    {
        SHARED Aligned16* to = (SHARED Aligned16*)(SHARED char*)smem;
        for (int i = threadIdx.x; i < layers * D * KT; i += THREADS) to[i] = load((Global)w + i * 16, false);
        __syncthreads();
    }
    const int lane = threadIdx.x & 15, high = upper() ? 8 : 0;
    const SHARED Aligned16* const rows = (const SHARED Aligned16*)(SHARED char*)smem + lane * KT;
    const long long r2 = (long long)r * r, waves = (long long)gridDim.x * (THREADS / 32);
    for (long long base = ((long long)blockIdx.x * (THREADS / 32) + threadIdx.x / 32) * (16 * MT); base < total; base += waves * 16 * MT) {
        Half16 h[MT][KT];
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const long long p = min(base + m * 16 + lane, total - 1);  // points beyond the end: computed, not stored
            const int i = int(p / r2), rest = int(p - i * r2), j = rest / r, k = rest - j * r;
            const float *a = xy + ((long long)i * r + j) * D, *b = xz + ((long long)i * r + k) * D, *c = yz + ((long long)j * r + k) * D;
#pragma unroll
            for (int n = 0; n < KT; ++n) {
                Half8 own;
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    const int at = n * 16 + high + q * 4;
                    const Float4 v = *(Four)(uintptr_t)(a + at) + *(Four)(uintptr_t)(b + at) + *(Four)(uintptr_t)(c + at);
#pragma unroll
                    for (int e = 0; e < 4; ++e) own[q * 4 + e] = silu(r16(v[e]));
                }
                h[m][n] = halves(own);
            }
        }
        for (int l = 0; l < layers; ++l) {
            Float8 sum[MT][KT];
#pragma unroll
            for (int m = 0; m < MT; ++m)
#pragma unroll
                for (int n = 0; n < KT; ++n) sum[m][n] = Float8{};
#pragma unroll
            for (int n = 0; n < KT; ++n)
#pragma unroll
                for (int k = 0; k < KT; ++k) {
                    const Half16 v = rows[(l * D + n * 16) * KT + k];
#pragma unroll
                    for (int m = 0; m < MT; ++m) sum[m][n] = multiply(v, h[m][k], sum[m][n]);
                }
#pragma unroll
            for (int n = 0; n < KT; ++n) {
                float b[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) b[e] = ((GLOBAL float*)bias)[l * D + n * 16 + 2 * e + (high ? 1 : 0)];
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    Half8 own;
#pragma unroll
                    for (int e = 0; e < 8; ++e) own[e] = silu(r16(sum[m][n][e] + b[e]));
                    h[m][n] = all(own);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            float s = 0.f;
#pragma unroll
            for (int n = 0; n < KT; ++n)
#pragma unroll
                for (int e = 0; e < 8; ++e) s += (float)in_upper(h[m][n][e + 8], h[m][n][e]) * ((GLOBAL float*)wl)[n * 16 + high + e];
            s += opposite(s);
            const long long p = base + m * 16 + lane;
            if (!high && p < total) out[p] = expf(fminf(s + *bl, 80.f) - 1.f);
        }
    }
}
