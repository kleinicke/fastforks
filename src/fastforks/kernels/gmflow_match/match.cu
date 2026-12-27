// Global matching in one pass: out[b, i] = sum_j softmax_j(scale * q_i . k_j) * v_j for 128-channel float16 features and
// two-channel float32 values, without storing the [N, M] scores: float16 products on the tensor cores, float32 sums and a
// running softmax in float32.
//
// A block owns 128 query rows, which stay in shared memory, and streams the keys in tiles of 64, 32 channels at a time. A warp
// computes the scores of 32 rows and 32 keys; a thread keeps a running (max, sum, sum * vx, sum * vy) of 4 rows over its keys.
// The 8 threads that share a row merge theirs at the end.
#include <cuda_fp16.h>
#include <stdint.h>
#include "tensor_core.h"

namespace {

constexpr int C = 128;   // feature channels (gmflow / unimatch, NeuFlow v2)
constexpr int BM = 128;  // query rows per block
constexpr int BN = 64;   // keys per tile
constexpr int BK = 32;   // channels per stage
constexpr int THREADS = 256;
constexpr int STAGES = 4, SLOTS = STAGES - LATE;  // key stages on their way or in use; in shared memory
constexpr int ROW = C * 2, STAGE = BN * BK * 2;   // bytes
constexpr float LOWEST = -1e30f;

__device__ __forceinline__ float exp2_fast(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void ldsm(uint32_t* r, uint32_t p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(p));
}

// Rows swap their 16-byte cells, so that the 8 threads that read the same cell of 8 rows use different banks.
__device__ __forceinline__ int q_at(int row, int cell) { return row * ROW + 16 * (cell ^ (row & 7)); }
__device__ __forceinline__ int k_at(int row, int cell) { return row * BK * 2 + 16 * (cell ^ ((row >> 1) & 3)); }

struct Row {
    float m, s, x, y;  // the largest score so far, and sums relative to it
};

__device__ __forceinline__ Row merge(Row a, Row b, float to_exp) {
    const float m = fmaxf(a.m, b.m), ea = exp2_fast((a.m - m) * to_exp), eb = exp2_fast((b.m - m) * to_exp);
    return {m, a.s * ea + b.s * eb, a.x * ea + b.x * eb, a.y * ea + b.y * eb};
}

}  // namespace

// q: [B, N, C], k: [B, M, C] float16, v: [B, M] float2, out: [B, N] float2.
// Grid (ceil(N / 128), B), 256 threads, C * BM * 2 + 4 * STAGE bytes of dynamic shared memory.
extern "C" __global__ void __launch_bounds__(THREADS, 2) match_half(
    const __half* __restrict__ q, const __half* __restrict__ k, const float2* __restrict__ v, float2* __restrict__ out,
    int n, int m, float scale
) {
    extern __shared__ __align__(16) unsigned char smem[];
    const uint32_t qs = (uint32_t)__cvta_generic_to_shared(smem), ks = qs + BM * ROW;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, batch = blockIdx.y, row0 = blockIdx.x * BM;
    q += (int64_t)batch * n * C;
    k += (int64_t)batch * m * C;
    v += (int64_t)batch * m;
    out += (int64_t)batch * n;
    const float to_exp = scale * 1.4426950408889634f;  // log2(e)

    constexpr int CELLS = C / 8;
    for (int e = tid; e < BM * CELLS; e += THREADS) {
        const int r = e / CELLS, c = e % CELLS;
        const bool ok = row0 + r < n;
        cp16(qs + q_at(r, c), q + (int64_t)(ok ? row0 + r : 0) * C + c * 8, ok);
    }
    // stage s: channels s % 4 * 32 ... of the 64 keys of tile s / 4; a cell of 8 channels per thread
    const int tiles = (m + BN - 1) / BN, steps = tiles * (C / BK);
    const int kr = tid / (BK / 8), kc = tid % (BK / 8);
    const __half* from = k + (int64_t)kr * C + kc * 8;
    const uint32_t to = ks + k_at(kr, kc);
    auto fetch = [&](int s) {
        if (s >= steps) return;
        const int key = s / (C / BK) * BN;
        const bool ok = key + kr < m;
        cp16(to + s % SLOTS * STAGE, from + (ok ? (int64_t)key * C + s % (C / BK) * BK : 0), ok);
    };
    for (int s = 0; s < SLOTS - 1; ++s) {
        fetch(s);
        cp_commit();
    }

    Row row[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) row[i] = {LOWEST, 0.f, 0.f, 0.f};
    const int col = warp / 4 * 32 + (lane & 3) * 2;  // the thread's first key; it has 2 of each 8
    const uint32_t la = qs + q_at(warp % 4 * 32 + (lane & 15), 0) - 16 * (lane & 7);  // see `load`
    const int a_swap = lane & 7, b_row = warp / 4 * 32 + (lane & 7) + (lane >> 4) * 8;
    float2 val[8];
    for (int tile = 0; tile < tiles; ++tile) {
        float acc[2][4][4];
#pragma unroll
        for (int e = 0; e < 32; ++e) acc[e / 16][e / 4 % 4][e % 4] = 0.f;
        const int key0 = tile * BN + col;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int key = key0 + j / 2 * 8 + j % 2;
            val[j] = key < m ? v[key] : make_float2(0.f, 0.f);
        }
#pragma unroll 1
        for (int s = 0; s < C / BK; ++s) {
            const int step = tile * (C / BK) + s;
            cp_wait<SLOTS - 2>();
            __syncthreads();
            fetch(step + SLOTS - 1);
            cp_commit();
            const uint32_t lb = ks + step % SLOTS * STAGE;
#pragma unroll
            for (int h = 0; h < 2; ++h) {  // 16 channels each
                uint32_t a[2][4], b[2][4];
#pragma unroll
                for (int i = 0; i < 2; ++i) ldsm(a[i], la + i * 16 * ROW + 16 * ((s * 4 + h * 2 + (lane >> 4)) ^ a_swap));
#pragma unroll
                for (int j = 0; j < 2; ++j) ldsm(b[j], lb + k_at(b_row + j * 16, h * 2 + (lane >> 3 & 1)));
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) mma16816(acc[i][j], a[i], b[j / 2][j % 2 * 2], b[j / 2][j % 2 * 2 + 1]);
            }
        }
        // the tile's scores are complete: add them to the running softmax
        float one[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) one[j] = key0 + j / 2 * 8 + j % 2 < m ? 1.f : 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float score[8], peak = row[i].m;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                score[j] = one[j] != 0.f ? acc[i / 2][j / 2][i % 2 * 2 + j % 2] : LOWEST;
                peak = fmaxf(peak, score[j]);
            }
            const float keep = exp2_fast((row[i].m - peak) * to_exp);
            row[i] = {peak, row[i].s * keep, row[i].x * keep, row[i].y * keep};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float p = exp2_fast((score[j] - peak) * to_exp) * one[j];
                row[i].s += p;
                row[i].x = fmaf(p, val[j].x, row[i].x);
                row[i].y = fmaf(p, val[j].y, row[i].y);
            }
        }
    }
    cp_wait_all();
    __syncthreads();
    // 4 lanes of each of 2 warps share a row
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int d = 1; d < 4; d *= 2) {
            const Row other = {__shfl_xor_sync(~0u, row[i].m, d), __shfl_xor_sync(~0u, row[i].s, d),
                               __shfl_xor_sync(~0u, row[i].x, d), __shfl_xor_sync(~0u, row[i].y, d)};
            row[i] = merge(row[i], other, to_exp);
        }
    float4* shared = reinterpret_cast<float4*>(smem);
    const int first = warp % 4 * 32 + lane / 4;  // rows first + 0, 8, 16, 24
    const bool writes = lane % 4 == 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if (writes && warp >= 4) shared[first + i * 8] = make_float4(row[i].m, row[i].s, row[i].x, row[i].y);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = first + i * 8;
        if (!writes || warp >= 4 || row0 + r >= n) continue;
        const Row all = merge(row[i], {shared[r].x, shared[r].y, shared[r].z, shared[r].w}, to_exp);
        out[row0 + r] = make_float2(all.x / all.s, all.y / all.s);
    }
}
