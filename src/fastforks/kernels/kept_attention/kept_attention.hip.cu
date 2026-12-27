// `kept_attention.cu` for AMD GPUs, on the matrix instructions of RDNA 3 (`../hip/wmma.h`): the same weights in another order.
// A lane has one query: S^T = K Q^T gives it that query's scores, O^T = V^T P^T takes its weights. They are kept as this product
// reads them, [batch, rows / 16, keys / 16, 16 rows, 16 keys], and `columns` turns the values once for all waves.
// Keys and values come straight from global memory; the barriers keep a block's waves at the same ones, in the cache.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "wmma.h"

constexpr int D = 128, TILES = D / 16, MM = 2, THREADS = 128;  // a wave has MM x 16 queries, a block four waves
#define KERNEL extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(THREADS, THREADS))) void

template <int BITS>
DEVICE void keep(Global q, Global k, uint4* kept, float* inverse, int all_rows, int rows, int keys, float scale_log2) {
    constexpr int DROP = BITS == 8 ? 5 : 0, PER = BITS / 8;
    const int lane = threadIdx.x & 15, first = (blockIdx.x * 4 + (threadIdx.x >> 5)) * MM, batch = blockIdx.y;
    const int row_tiles = (rows + 15) / 16, tiles = (keys + 15) / 16, stride = (keys + 63) / 64 * 4;
    q += (int64_t)batch * all_rows * D, k += (int64_t)batch * keys * D, inverse += (int64_t)batch * rows;
    kept += ((int64_t)batch * row_tiles + first) * stride * 16 * PER + lane * PER;
    Half16 a[MM][TILES];
    float most[MM], sum[MM] = {}, error[MM] = {};
#pragma unroll
    for (int m = 0; m < MM; ++m) {
        most[m] = -INFINITY;
#pragma unroll
        for (int c = 0; c < TILES; ++c) a[m][c] = load(q + (int64_t)min((first + m) * 16 + lane, rows - 1) * D + c * 16, false);
    }
    for (int pass = 0; pass < 2; ++pass) {
        for (int t = 0; t < tiles; ++t) {
            if (t % 4 == 0) __syncthreads();
            Float8 s[MM] = {};
            const Global row = k + (int64_t)min(t * 16 + lane, keys - 1) * D;
#pragma unroll
            for (int c = 0; c < TILES; ++c) {
                const Half16 b = load(row + c * 16, false);
#pragma unroll
                for (int m = 0; m < MM; ++m) s[m] = multiply(b, a[m][c], s[m]);
            }
#pragma unroll
            for (int m = 0; m < MM; ++m) {
                float x[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) x[e] = t * 16 + 2 * e + (upper() ? 1 : 0) < keys ? s[m][e] * scale_log2 : -INFINITY;
                if (pass == 0) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) most[m] = fmaxf(most[m], x[e]);
                    continue;
                }
                uint32_t w[4 * PER] = {};
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float exact = __builtin_amdgcn_exp2f(x[e] - most[m] - 8.f) + error[m];
                    const uint32_t half = __builtin_bit_cast(unsigned short, (_Float16)fmaxf(exact, 0.f));
                    const uint32_t code = (half + (1u << DROP >> 1)) >> DROP;
                    const float is = (float)__builtin_bit_cast(_Float16, (unsigned short)(code << DROP));
                    error[m] = exact - is, sum[m] += is;
                    w[e * PER / 2] |= code << ((BITS == 8 ? e % 2 * 16 : 0) + (upper() ? BITS : 0));
                }
#pragma unroll
                for (int i = 0; i < 4 * PER; ++i) w[i] |= opposite(w[i]);
                if (!upper() && first + m < row_tiles) {
                    uint4* to = kept + ((int64_t)m * stride + t) * 16 * PER;
#pragma unroll
                    for (int i = 0; i < PER; ++i) to[i] = make_uint4(w[4 * i], w[4 * i + 1], w[4 * i + 2], w[4 * i + 3]);
                }
            }
        }
        if (pass == 0)
#pragma unroll
            for (int m = 0; m < MM; ++m) most[m] = fmaxf(most[m], opposite(most[m]));
    }
#pragma unroll
    for (int m = 0; m < MM; ++m) {
        const float all = sum[m] + opposite(sum[m]);
        const int row = (first + m) * 16 + lane;
        if (row < rows && !upper()) inverse[row] = 1.f / all;
    }
}

// v [batch, keys, 128] -> turned [batch, keys / 16, 128, 16 keys], zeros after the last key; grid (keys / 16, batch)
KERNEL columns(const __half* v_, __half* turned, int keys) {
    const Global v = (Global)v_ + ((int64_t)blockIdx.y * keys + blockIdx.x * 16) * D + threadIdx.x;
    Half16 all;
#pragma unroll
    for (int i = 0; i < 16; ++i) all[i] = blockIdx.x * 16 + i < keys ? v[i * D] : (_Float16)0;
    *(Aligned16*)(turned + (((int64_t)blockIdx.y * gridDim.x + blockIdx.x) * D + threadIdx.x) * 16) = all;
}

// out = base + gamma (P V), v as `columns` leaves it. All sums are fp32.
template <int BITS>
DEVICE void read(const uint4* kept_, const float* inverse, Global v, Global base, Global gamma, __half* out, int all_rows, int rows,
                 int keys, int base_step, int out_step) {
    constexpr int PER = BITS / 8;
    typedef GLOBAL uint32_t* Words;
    const int lane = threadIdx.x & 15, first = (blockIdx.x * 4 + (threadIdx.x >> 5)) * MM, batch = blockIdx.y;
    const int row_tiles = (rows + 15) / 16, tiles = (keys + 15) / 16, stride = (keys + 63) / 64 * 4;
    v += (int64_t)batch * tiles * D * 16 + lane * 16, inverse += (int64_t)batch * rows;
    Words p[MM];
    Float8 sum[MM][TILES];
#pragma unroll
    for (int m = 0; m < MM; ++m) {
        p[m] = (Words)kept_ + (((int64_t)batch * row_tiles + min(first + m, row_tiles - 1)) * stride * 16 + lane) * 4 * PER;
#pragma unroll
        for (int c = 0; c < TILES; ++c) sum[m][c] = Float8{};
    }
    for (int t = 0; t < tiles; ++t) {
        if (t % 4 == 0) __syncthreads();
        Half16 b[MM];
#pragma unroll
        for (int m = 0; m < MM; ++m) {
            const Words from = p[m] + (int64_t)t * 64 * PER;
            if (BITS == 16) {
                b[m] = load((Global)from, false);
                continue;
            }
            typedef uint32_t Uint4 __attribute__((vector_size(16)));
            typedef uint32_t Uint8 __attribute__((vector_size(32)));
            const Uint4 w = *(GLOBAL Uint4*)from;
            Uint8 h;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                h[2 * i] = (w[i] & 0xffu) << 5 | (w[i] & 0xff00u) << 13;
                h[2 * i + 1] = (w[i] >> 16 & 0xffu) << 5 | (w[i] >> 24) << 21;
            }
            b[m] = __builtin_bit_cast(Half16, h);
        }
#pragma unroll
        for (int c = 0; c < TILES; ++c) {
            const Half16 a = load(v + ((int64_t)t * D + c * 16) * 16, false);
#pragma unroll
            for (int m = 0; m < MM; ++m) sum[m][c] = multiply(a, b[m], sum[m][c]);
        }
    }
    const float g = (float)*gamma;
#pragma unroll
    for (int m = 0; m < MM; ++m) {
        const int row = (first + m) * 16 + lane;
        if (row >= rows) continue;
        const float by = g * inverse[row];
        const int64_t at = (int64_t)batch * all_rows + row;
#pragma unroll
        for (int c = 0; c < TILES; ++c) {
            const Float8 mine = sum[m][c];
            const Global from = base + at * base_step + c * 16;
            __half* to = out + at * out_step + c * 16;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int i = 2 * e + (upper() ? 1 : 0);
                ((_Float16*)to)[i] = (_Float16)fmaf(mine[e], by, (float)from[i]);
            }
        }
    }
}

#define KEPT(BITS)                                                                                                             \
    KERNEL keep##BITS(const __half* q, const __half* k, uint4* kept, float* inverse, int all_rows, int rows, int keys,         \
                      float scale_log2) {                                                                                      \
        keep<BITS>((Global)q, (Global)k, kept, inverse, all_rows, rows, keys, scale_log2);                                     \
    }                                                                                                                          \
    KERNEL readout##BITS(const uint4* kept, const float* inverse, const __half* v, const __half* base, const __half* gamma,    \
                         __half* out, int all_rows, int rows, int keys, int base_step, int out_step) {                         \
        read<BITS>(kept, inverse, (Global)v, (Global)base, (Global)gamma, out, all_rows, rows, keys, base_step, out_step);     \
    }
KEPT(8)
KEPT(16)
