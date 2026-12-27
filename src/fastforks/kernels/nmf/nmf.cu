// The multiplicative updates of a non-negative factorisation x = c b^T of rank 64 (`shared.mscan.nmf`), one kernel per update of c
// and two per update of b: fp16 tensor-core products with fp32 sums, everything else in fp32.
//   coefficients:  c <- c (x b) / (c (b^T b) + eps)
//   products:      x^T c and c^T c, the sums over a part of the rows
//   update_bases:  b <- b (x^T c) / (b (c^T c) + eps), and b^T b
// The products take c and b in fp16, so both are kept as c' = c s and b' = b / s with a scale s per component that makes the
// root mean square of a column of c' about 1. That cancels in the updates but for eps. x [N, D] is fp16, c' [N, 64], b' [D, 64]
// and s are fp32; next to them c' [N, 64] and b' [64, D] in fp16 for the products.
#include <cuda_fp16.h>
#include <stdint.h>
#include "tensor_core.h"

#define DEVICE __device__ __forceinline__
using Hf = __half;

constexpr int R = 64, THREADS = 128;  // rank; a warp computes 32 x 32 of a block's 64 x 64 outputs
constexpr float EPS = 1e-6f;

DEVICE uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVICE uint32_t pack2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}
DEVICE void ldsm(const void* at, uint32_t (&r)[4]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(at)));
}
DEVICE void ldsm_t(const void* at, uint32_t (&r)[4]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(at)));
}
// Rows of `C` values, 32 or 64: the 8 rows of a matrix load spread over the banks
template <int C>
DEVICE int at(int row, int chunk) { return row * C + ((chunk ^ (C == 64 ? row & 7 : row >> 1 & 3)) << 3); }

struct Warp {  // of the 2 x 2 in a block, and the thread's outputs: rows (lane / 4) and 8 below, columns 2 (lane % 4) + {0, 1}, by 16 and 8
    int lane = threadIdx.x & 31, row0 = (threadIdx.x >> 6) * 32, column0 = (threadIdx.x >> 5 & 1) * 32;
    DEVICE int row(int m, int j) const { return row0 + m * 16 + (j >> 1) * 8 + (lane >> 2); }
    DEVICE int column(int n) const { return column0 + n * 8 + (lane & 3) * 2; }
};
// sum += a b over `K` columns of a and rows of b. A row of a holds the K values (else, TA: a column), so does a column of b (else, not
// TB: a row).
template <bool TA, bool TB, int K, int CA, int CB>
DEVICE void multiply(const Warp& w, const Hf* sa, const Hf* sb, float (&sum)[2][4][4]) {
#pragma unroll
    for (int k = 0; k < K; k += 16) {
        uint32_t a[2][4], b[2][4];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (TA) ldsm_t(sa + at<CA>(k + (w.lane & 7) + (w.lane >> 4) * 8, w.row0 / 8 + i * 2 + (w.lane >> 3 & 1)), a[i]);
            else ldsm(sa + at<CA>(w.row0 + i * 16 + (w.lane & 15), k / 8 + (w.lane >> 4)), a[i]);
            if (TB) ldsm_t(sb + at<CB>(k + (w.lane & 15), w.column0 / 8 + i * 2 + (w.lane >> 4)), b[i]);
            else ldsm(sb + at<CB>(w.column0 + (i * 2 + (w.lane >> 4)) * 8 + (w.lane & 7), k / 8 + (w.lane >> 3 & 1)), b[i]);
        }
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int n = 0; n < 4; ++n) mma16816(sum[m][n], a[m], b[n >> 1][(n & 1) * 2], b[n >> 1][(n & 1) * 2 + 1]);
    }
}
// `rows` rows of 8 `chunks` values to shared memory, zeros from row `count` on
template <int C>
DEVICE void load(Hf* to, const Hf* from, int step, int rows, int count) {
#pragma unroll
    for (int i = threadIdx.x; i < rows * (C / 8); i += THREADS) {
        const int r = i / (C / 8), c = i % (C / 8);
        const bool ok = r < count;
        cp16(smem_u32(to + at<C>(r, c)), from + (ok ? (int64_t)r * step : 0) + c * 8, ok);
    }
}
DEVICE float4 operator+(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
// The sum of `parts` 64 x 64 matrices, `step` values apart, times `scale` in fp16
DEVICE void load_sum(Hf* to, const float* from, int parts, int step, float scale) {
#pragma unroll
    for (int i = threadIdx.x; i < R * R / 4; i += THREADS) {
        float4 v = {};
        for (int p = 0; p < parts; ++p) v = v + *reinterpret_cast<const float4*>(from + (int64_t)p * step + i * 4);
        Hf* h = to + at<R>(i / 16, i % 16 / 2) + i % 2 * 4;
        *reinterpret_cast<uint32_t*>(h) = pack2(v.x * scale, v.y * scale);
        *reinterpret_cast<uint32_t*>(h + 2) = pack2(v.z * scale, v.w * scale);
    }
}

// Blocks of 64 rows. gain: what `update_bases` multiplied s with, for the c of the last call; null: c = softmax(x b), s = 1.
// gram: b'^T b' in D / 64 parts.
extern "C" __global__ void __launch_bounds__(THREADS) coefficients(const Hf* __restrict__ x, const Hf* __restrict__ bases,
                                                                   const float* __restrict__ gram, const float* __restrict__ scale,
                                                                   const float* __restrict__ gain, float* __restrict__ c,
                                                                   Hf* __restrict__ c16, int N, int D) {
    constexpr int K = 32, STAGES = 3;
    __shared__ __align__(128) Hf smem[8 * R * R / 2];  // 32 KB
    const Warp w;
    const int first = blockIdx.x * 64, count = N - first, tid = threadIdx.x, lane = w.lane;
    x += (int64_t)first * D, c += (int64_t)first * R, c16 += (int64_t)first * R;
    auto stage = [&](int s) { return smem + s % STAGES * 2 * 64 * K; };
    auto fetch = [&](int s) {
        if (s * K < D) load<K>(stage(s), x + s * K, D, 64, count), load<K>(stage(s) + 64 * K, bases + s * K, D, 64, 64);
        cp_commit();
    };
    float num[2][4][4] = {}, den[2][4][4] = {};
    fetch(0), fetch(1);
    for (int s = 0; s * K < D; ++s) {
        cp_wait<1>();
        __syncthreads();
        fetch(s + 2);
        multiply<false, false, K, K, K>(w, stage(s), stage(s) + 64 * K, num);
    }
    cp_wait_all();
    __syncthreads();
    float* now = reinterpret_cast<float*>(smem);  // [64, 64]
    Hf *now16 = smem + 2 * R * R, *g16 = smem + 3 * R * R;
    if (!gain) {
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int n = 0; n < 4; ++n)
#pragma unroll
                for (int j = 0; j < 4; ++j) now[w.row(m, j) * R + w.column(n) + (j & 1)] = num[m][n][j];
        __syncthreads();
        // Two threads a row, 32 values each: both add up the whole row
        const float* row = now + tid / 2 * R;
        float most = row[0], sum = 0.f, v[32];
        for (int i = 1; i < R; ++i) most = fmaxf(most, row[i]);
        for (int i = 0; i < R; ++i) sum += expf(row[i] - most);
#pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = expf(row[tid % 2 * 32 + i] - most) / sum;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 32; ++i) now[tid / 2 * R + tid % 2 * 32 + i] = v[i];
    } else {
#pragma unroll
        for (int i = tid; i < R * R / 4; i += THREADS) {
            const float4 g = reinterpret_cast<const float4*>(gain)[i % 16];
            float4 v = i / 16 < count ? reinterpret_cast<const float4*>(c)[i] : float4{};
            v.x *= g.x, v.y *= g.y, v.z *= g.z, v.w *= g.w;
            reinterpret_cast<float4*>(now)[i] = v;
        }
    }
    load_sum(g16, gram, D / 64, R * R, 1.f / D);
    __syncthreads();
#pragma unroll
    for (int i = tid; i < R * R / 2; i += THREADS) {
        const float2 v = reinterpret_cast<const float2*>(now)[i];
        *reinterpret_cast<uint32_t*>(now16 + at<R>(i / 32, i % 32 / 4) + i % 4 * 2) = pack2(v.x, v.y);
    }
    __syncthreads();
    multiply<false, true, R, R, R>(w, now16, g16, den);
    __syncthreads();
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float* v = now + w.row(m, j) * R + w.column(n) + (j & 1);
                *v = *v * num[m][n][j] / (den[m][n][j] * D + EPS / scale[w.column(n) + (j & 1)]);
            }
    __syncthreads();
#pragma unroll
    for (int i = tid; i < R * R / 4; i += THREADS) {
        if (i / 16 >= count) break;
        const float4 v = reinterpret_cast<const float4*>(now)[i];
        reinterpret_cast<float4*>(c)[i] = v;
        reinterpret_cast<uint2*>(c16)[i] = {pack2(v.x, v.y), pack2(v.z, v.w)};
    }
}

// Block (tile, part): columns 64 tile ... of x, or c' for the last tile, times c', over `rows` rows (a multiple of 32) from part * rows on
extern "C" __global__ void __launch_bounds__(THREADS) products(const Hf* __restrict__ x, const Hf* __restrict__ c16, float* __restrict__ out,
                                                               int N, int D, int rows) {
    constexpr int K = 32, STAGES = 3;
    __shared__ __align__(128) Hf smem[STAGES * 2 * K * R];
    const Warp w;
    const int first = blockIdx.y * rows, end = min(first + rows, N);
    const bool own = blockIdx.x * 64 == D;
    const Hf* a = own ? c16 : x + blockIdx.x * 64;
    auto stage = [&](int s) { return smem + s % STAGES * 2 * K * R; };
    auto fetch = [&](int s) {
        const int r = first + s * K;
        if (r < end) load<R>(stage(s), a + (int64_t)r * (own ? R : D), own ? R : D, K, end - r), load<R>(stage(s) + K * R, c16 + (int64_t)r * R, R, K, end - r);
        cp_commit();
    };
    float sum[2][4][4] = {};
    fetch(0), fetch(1);
    for (int s = 0; first + s * K < end; ++s) {
        cp_wait<1>();
        __syncthreads();
        fetch(s + 2);
        multiply<true, true, K, R, R>(w, stage(s), stage(s) + K * R, sum);
    }
    out += ((int64_t)blockIdx.y * gridDim.x + blockIdx.x) * R * R;
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int j = 0; j < 4; j += 2)
                *reinterpret_cast<float2*>(out + w.row(m, j) * R + w.column(n)) = make_float2(sum[m][n][j], sum[m][n][j + 1]);
}

// Blocks of 64 columns of x. sums: of `products`, D / 64 + 1 tiles in `parts` parts. The scale doubles as c' changes its size: `gain`.
extern "C" __global__ void __launch_bounds__(THREADS) update_bases(const float* __restrict__ sums, const float* __restrict__ scale,
                                                                   float* __restrict__ b, Hf* __restrict__ b16, float* __restrict__ gram,
                                                                   float* __restrict__ new_scale, float* __restrict__ gain, int N, int D, int parts) {
    __shared__ __align__(128) Hf old16[R * R], g16[R * R];
    __shared__ float now[R * R], g[R];
    const Warp w;
    const int tile = blockIdx.x, tiles = D / 64, tid = threadIdx.x, step = (tiles + 1) * R * R;
    b += tile * R * R, b16 += tile * 64, gram += tile * R * R;
    load_sum(g16, sums + tiles * R * R, parts, step, 1.f / N);
    if (tid < R) {
        float s = 0.f;
        for (int p = 0; p < parts; ++p) s += sums[(int64_t)p * step + tiles * R * R + tid * (R + 1)];
        g[tid] = s > 0.f ? sqrtf(N / s) : 1.f;
        if (tile == 0) gain[tid] = g[tid], new_scale[tid] = scale[tid] * g[tid];
    }
#pragma unroll
    for (int i = tid; i < R * R / 4; i += THREADS) {
        const float4 v = reinterpret_cast<const float4*>(b)[i];
        reinterpret_cast<float4*>(now)[i] = v;
        Hf* h = old16 + at<R>(i / 16, i % 16 / 2) + i % 2 * 4;
        *reinterpret_cast<uint32_t*>(h) = pack2(v.x, v.y);
        *reinterpret_cast<uint32_t*>(h + 2) = pack2(v.z, v.w);
    }
    float num[2][4][4] = {}, den[2][4][4] = {}, own[2][4][4] = {};
    for (int p = 0; p < parts; ++p) {
        const float* s = sums + (int64_t)p * step + tile * R * R;
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int n = 0; n < 4; ++n)
#pragma unroll
                for (int j = 0; j < 4; j += 2) {
                    const float2 v = *reinterpret_cast<const float2*>(s + w.row(m, j) * R + w.column(n));
                    num[m][n][j] += v.x, num[m][n][j + 1] += v.y;
                }
    }
    __syncthreads();
    multiply<false, true, R, R, R>(w, old16, g16, den);
    __syncthreads();
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int row = w.row(m, j), column = w.column(n) + (j & 1);
                const float v = now[row * R + column] * num[m][n][j] / (den[m][n][j] * N + EPS * scale[column]) / g[column];
                now[row * R + column] = v;
                old16[at<R>(row, column / 8) + column % 8] = __float2half_rn(v);
            }
    __syncthreads();
    multiply<true, true, R, R, R>(w, old16, old16, own);
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int j = 0; j < 4; j += 2)
                *reinterpret_cast<float2*>(gram + w.row(m, j) * R + w.column(n)) = make_float2(own[m][n][j], own[m][n][j + 1]);
#pragma unroll
    for (int i = tid; i < R * R / 4; i += THREADS) reinterpret_cast<float4*>(b)[i] = reinterpret_cast<const float4*>(now)[i];
#pragma unroll
    for (int i = tid; i < R * R / 8; i += THREADS) {  // b16 [64, D]: component i / 8, 8 columns of x
        const int r = i / 8, d = i % 8 * 8;
        __align__(16) Hf v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = old16[at<R>(d + j, r / 8) + r % 8];
        *reinterpret_cast<uint4*>(b16 + (int64_t)r * D + d) = *reinterpret_cast<const uint4*>(v);
    }
}
