// Attention with one head of 128 whose weights serve several sets of values: `keep` stores softmax(scale Q K^T), `readout`
// multiplies it with values. Reading a weight costs less than computing it again; memory traffic limits that product.
//
// A weight is 2^-8 times that over the largest one of its row, as a float16 or, for half the memory, as a byte: 3 bits of
// exponent, 5 of mantissa (`<< 5` makes the float16), within 1.6 % or 2^-12 of the largest one; each thread adds its
// rounding error to its next weight, so that sums over some neighbouring keys are far closer. `inverse`: 1 / (the row's sum).
// Layout: [batch, rows / 16, keys / 64, BITS / 4, 32 lanes, 16 bytes], rows padded to 16 and keys to 64: what a thread of a warp
// needs for products of 16 rows x 16 keys x 8 columns: rows lane / 4 and 8 below, keys 2 (lane % 4) + {0, 1} of each 8.
#include <cuda_fp16.h>
#include <stdint.h>
#include "tensor_core.h"

#define DEVICE __device__ __forceinline__
using Hf = __half;

constexpr int D = 128, KEYS = 64, THREADS = 128;  // 4 warps, each with RM x 16 rows; keys per tile

DEVICE uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVICE void ldsm(uint32_t at, uint32_t (&r)[4]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
}
DEVICE void ldsm_t(uint32_t at, uint32_t (&r)[4]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
}
DEVICE float exp2_(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
DEVICE uint32_t pack2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}
DEVICE float2 unpack2(uint32_t v) { return __half22float2(*reinterpret_cast<const __half2*>(&v)); }
DEVICE void add4(float (&to)[4], const uint32_t (&x)[2]) {
    const float2 a = unpack2(x[0]), b = unpack2(x[1]);
    to[0] += a.x, to[1] += a.y, to[2] += b.x, to[3] += b.y;
}
DEVICE float over_row(float x) {  // the sum over the 4 threads that share a row
    x += __shfl_xor_sync(0xffffffffu, x, 1);
    return x + __shfl_xor_sync(0xffffffffu, x, 2);
}
DEVICE int swizzled(int row, int chunk) { return row * D + ((chunk ^ (row & 7)) << 3); }
// `count` rows from `first` on to shared memory, zeros after the last of `rows`
DEVICE void load(Hf* to, const Hf* from, int first, int count, int rows) {
#pragma unroll 8
    for (int c = threadIdx.x; c < count * (D / 8); c += THREADS) {
        const int r = c / (D / 8), row = first + r;
        cp16(smem_u32(to + swizzled(r, c % (D / 8))), from + (int64_t)min(row, rows - 1) * D + c % (D / 8) * 8, row < rows);
    }
}

// q [batch, rows, 128], k [batch, keys, 128]; scale_log2 = scale * log2(e). The first pass over the keys finds the largest
// score, the second one writes the weights.
constexpr int KEEP_ROWS = 64;
template <int BITS>
DEVICE void keep(const Hf* q, const Hf* k, uint4* kept, float* inverse, int all_rows, int rows, int keys, float scale_log2) {
    constexpr int WORDS = BITS / 4, DROP = BITS == 8 ? 5 : 0;
    __shared__ __align__(128) Hf smem[2][KEYS * D];
    const int lane = threadIdx.x & 31, tile = blockIdx.x * 4 + (threadIdx.x >> 5), batch = blockIdx.y;
    const int row_tiles = (rows + 15) / 16, tiles = (keys + KEYS - 1) / KEYS;
    q += (int64_t)batch * all_rows * D, k += (int64_t)batch * keys * D, inverse += (int64_t)batch * rows;
    kept += ((int64_t)batch * row_tiles + tile) * tiles * WORDS * 32 + lane;
    load(smem[0], q, blockIdx.x * KEEP_ROWS, KEEP_ROWS, rows);
    cp_commit();
    cp_wait<0>();
    __syncthreads();
    uint32_t a[D / 16][4], b[4];
#pragma unroll
    for (int i = 0; i < D / 16; ++i) ldsm(smem_u32(smem[0] + swizzled((threadIdx.x >> 5) * 16 + (lane & 15), i * 2 + (lane >> 4))), a[i]);
    __syncthreads();
    load(smem[0], k, 0, KEYS, keys);
    cp_commit();
    float most[2] = {-INFINITY, -INFINITY}, sum[2] = {}, error[2] = {};
    for (int step = 0; step < 2 * tiles; ++step) {
        const int t = step < tiles ? step : step - tiles;
        cp_wait<0>();
        __syncthreads();
        if (step + 1 < 2 * tiles) load(smem[(step + 1) & 1], k, (t + 1 < tiles ? t + 1 : 0) * KEYS, KEYS, keys);
        cp_commit();
        float s[KEYS / 8][4] = {};
#pragma unroll
        for (int i = 0; i < D / 16; i += 2) {  // float16 sums over 32 columns
            uint32_t part[KEYS / 8][2] = {};
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int n = 0; n < KEYS / 8; n += 2) {
                    ldsm(smem_u32(smem[step & 1] + swizzled((n + (lane >> 4)) * 8 + (lane & 7), (i + j) * 2 + ((lane >> 3) & 1))), b);
                    mma16816(part[n], a[i + j], b[0], b[1]);
                    mma16816(part[n + 1], a[i + j], b[2], b[3]);
                }
#pragma unroll
            for (int n = 0; n < KEYS / 8; ++n) add4(s[n], part[n]);
        }
#pragma unroll
        for (int n = 0; n < KEYS / 8; ++n)
#pragma unroll
            for (int j = 0; j < 4; ++j)
                s[n][j] = t * KEYS + n * 8 + (lane & 3) * 2 + (j & 1) < keys ? s[n][j] * scale_log2 : -INFINITY;
        if (step < tiles) {
#pragma unroll
            for (int n = 0; n < KEYS / 8; ++n)
#pragma unroll
                for (int j = 0; j < 4; ++j) most[j >> 1] = fmaxf(most[j >> 1], s[n][j]);
            if (step + 1 == tiles)
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    most[r] = fmaxf(most[r], __shfl_xor_sync(0xffffffffu, most[r], 1));
                    most[r] = fmaxf(most[r], __shfl_xor_sync(0xffffffffu, most[r], 2));
                }
            continue;
        }
        uint32_t w[WORDS][4] = {};
#pragma unroll
        for (int n = 0; n < KEYS / 8; ++n)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = j >> 1;
                const float exact = exp2_(s[n][j] - most[r] - 8.f) + error[r];
                const uint32_t code = (__half_as_ushort(__float2half_rn(fmaxf(exact, 0.f))) + (1u << DROP >> 1)) >> DROP;
                const float is = __half2float(__ushort_as_half((unsigned short)(code << DROP)));
                error[r] = exact - is, sum[r] += is;
                if (BITS == 8)
                    w[n >> 2][n & 3] |= code << ((j & 1) * 16 + r * 8);  // bytes 0 and 2: row lane / 4, 1 and 3: 8 below
                else
                    w[n >> 1][(n & 1) * 2 + r] |= code << ((j & 1) * 16);  // as the product takes them
            }
#pragma unroll
        for (int i = 0; i < WORDS; ++i)
            if (tile < row_tiles) kept[(t * WORDS + i) * 32] = make_uint4(w[i][0], w[i][1], w[i][2], w[i][3]);
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const float all = over_row(sum[r]);
        const int row = tile * 16 + r * 8 + (lane >> 2);
        if (row < rows && (lane & 3) == 0) inverse[row] = 1.f / all;
    }
}

// out = base + gamma (P V): v [batch, keys, 128] packed, base and out [batch, all_rows, 128] with `base_step` and `out_step`
// values from row to row. Partial sums over 64 keys in float16 (|v| < 1000), the others in float32.
template <int BITS, int RM>
DEVICE void read(const uint4* kept, const float* inverse, const Hf* v, const Hf* base, const Hf* gamma, Hf* out, int all_rows, int rows,
                 int keys, int base_step, int out_step) {
    constexpr int WORDS = BITS / 4;
    __shared__ __align__(128) Hf smem[2][KEYS * D];
    const int lane = threadIdx.x & 31, first = (blockIdx.x * 4 + (threadIdx.x >> 5)) * RM, batch = blockIdx.y;
    const int row_tiles = (rows + 15) / 16, tiles = (keys + KEYS - 1) / KEYS;
    v += (int64_t)batch * keys * D, inverse += (int64_t)batch * rows;
    const uint4* p[RM];
#pragma unroll
    for (int m = 0; m < RM; ++m) p[m] = kept + ((int64_t)batch * row_tiles + min(first + m, row_tiles - 1)) * tiles * WORDS * 32 + lane;
    uint4 next[RM][WORDS];
    auto weights = [&](int t) {
#pragma unroll
        for (int m = 0; m < RM; ++m)
#pragma unroll
            for (int i = 0; i < WORDS; ++i) next[m][i] = p[m][(t * WORDS + i) * 32];
    };
    float sum[RM][D / 8][4] = {};
    load(smem[0], v, 0, KEYS, keys);
    cp_commit();
    weights(0);
    for (int t = 0; t < tiles; ++t) {
        uint32_t a[RM][4][4];  // by 16 keys
#pragma unroll
        for (int m = 0; m < RM; ++m)
#pragma unroll
            for (int i = 0; i < WORDS; ++i) {
                const uint32_t w[4] = {next[m][i].x, next[m][i].y, next[m][i].z, next[m][i].w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (BITS == 16) {
                        a[m][i][j] = w[j];
                        continue;
                    }
                    a[m][i * 2 + j / 2][j % 2 * 2] = (w[j] & 0x00ff00ffu) << 5;
                    a[m][i * 2 + j / 2][j % 2 * 2 + 1] = (w[j] & 0xff00ff00u) >> 3;
                }
            }
        cp_wait<0>();
        __syncthreads();
        if (t + 1 < tiles) {
            weights(t + 1);
            load(smem[(t + 1) & 1], v, (t + 1) * KEYS, KEYS, keys);
        }
        cp_commit();
#pragma unroll
        for (int u = 0; u < D / 8; u += 2) {
            uint32_t part[RM][2][2] = {}, b[4];
#pragma unroll
            for (int i = 0; i < KEYS / 16; ++i) {
                ldsm_t(smem_u32(smem[t & 1] + swizzled(i * 16 + (lane & 15), u + (lane >> 4))), b);
#pragma unroll
                for (int m = 0; m < RM; ++m) {
                    mma16816(part[m][0], a[m][i], b[0], b[1]);
                    mma16816(part[m][1], a[m][i], b[2], b[3]);
                }
            }
#pragma unroll
            for (int m = 0; m < RM; ++m) add4(sum[m][u], part[m][0]), add4(sum[m][u + 1], part[m][1]);
        }
    }
    const float g = __half2float(*gamma);
#pragma unroll
    for (int m = 0; m < RM; ++m)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = (first + m) * 16 + r * 8 + (lane >> 2);
            if (row >= rows) continue;
            const float f = g * inverse[row];
            const int64_t at = (int64_t)batch * all_rows + row;
#pragma unroll
            for (int u = 0; u < D / 8; ++u) {
                const int c = u * 8 + (lane & 3) * 2;
                const float2 x = __half22float2(*reinterpret_cast<const __half2*>(base + at * base_step + c));
                *reinterpret_cast<uint32_t*>(out + at * out_step + c) =
                    pack2(x.x + f * sum[m][u][2 * r], x.y + f * sum[m][u][2 * r + 1]);
            }
        }
}

// Bytes are for many rows: 128 of them a block load the values half as often as 64, which spread few rows over the GPU
#define KEPT(BITS)                                                                                                                 \
    extern "C" __global__ void __launch_bounds__(THREADS, 3) keep##BITS(                                                          \
        const Hf* __restrict__ q, const Hf* __restrict__ k, uint4* __restrict__ kept, float* __restrict__ inverse, int all_rows,  \
        int rows, int keys, float scale_log2) {                                                                                   \
        keep<BITS>(q, k, kept, inverse, all_rows, rows, keys, scale_log2);                                                        \
    }                                                                                                                             \
    extern "C" __global__ void __launch_bounds__(THREADS, 2) readout##BITS(                                                       \
        const uint4* __restrict__ kept, const float* __restrict__ inverse, const Hf* __restrict__ v, const Hf* __restrict__ base, \
        const Hf* __restrict__ gamma, Hf* __restrict__ out, int all_rows, int rows, int keys, int base_step, int out_step) {      \
        read<BITS, 16 / BITS>(kept, inverse, v, base, gamma, out, all_rows, rows, keys, base_step, out_step);                     \
    }
KEPT(8)
KEPT(16)
