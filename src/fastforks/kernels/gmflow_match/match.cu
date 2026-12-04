// Global matching in one pass: out[b, i] = sum_j softmax_j(q_i . k_j) * v_j for 128-channel float32 features and
// two-channel values, without storing the [N, M] scores (flash-style online softmax, float32 FMA throughout).
//
// A block owns 128 query rows (their 128 x 128 features stay in shared memory) and streams the keys in tiles of 128,
// 16 channels at a time (double-buffered through registers). Each thread computes an 8 x 8 score tile and keeps a
// running (max, sum, sum * vx, sum * vy) per row over its own columns; the 16 threads sharing a row merge at the end.
#include <math_constants.h>
#include <stdint.h>

namespace {

constexpr int C = 128;   // feature channels (gmflow / unimatch)
constexpr int BM = 128;  // query rows per block
constexpr int BN = 128;  // keys per tile
constexpr int BK = 32;   // channels per pipeline step
constexpr int THREADS = 256;

struct Row {
    float m, s, x, y;
};

__device__ __forceinline__ Row merge(Row a, Row b) {
    float m = fmaxf(a.m, b.m);
    if (m == -CUDART_INF_F) return a;
    float ea = __expf(a.m - m), eb = __expf(b.m - m);
    return {m, a.s * ea + b.s * eb, a.x * ea + b.x * eb, a.y * ea + b.y * eb};
}

}  // namespace

// qt: [B, C, N] float32 (queries, channel-major), kt: [B, C, M] float32 (keys pre-scaled by 1 / sqrt(C)),
// v: [B, M] float2, out: [B, N] float2. Grid (ceil(N / 128), B), 256 threads, (C + 2 * BK) * 128 * 4 B dynamic smem.
extern "C" __global__ void __launch_bounds__(THREADS, 1) match_fused(
    const float* __restrict__ qt, const float* __restrict__ kt, const float2* __restrict__ v, float2* __restrict__ out,
    int n, int m
) {
    extern __shared__ __align__(16) float smem[];
    float* qs = smem;               // [C][BM]
    float* ks = smem + C * BM;      // [2][BK][BN]
    const int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
    const int row0 = blockIdx.x * BM, batch = blockIdx.y;
    qt += int64_t(batch) * C * n;
    kt += int64_t(batch) * C * m;
    v += int64_t(batch) * m;

    for (int e = tid; e < C * BM; e += THREADS) {
        int c = e / BM, r = e % BM;
        qs[e] = row0 + r < n ? qt[int64_t(c) * n + row0 + r] : 0.0f;
    }
    // the next 16 channels of a key tile: 2048 floats, 8 per thread, coalesced along the keys
    float stage[BK * BN / THREADS];
    auto fetch = [&](int key0, int c0) {
#pragma unroll
        for (int i = 0; i < BK * BN / THREADS; ++i) {
            int e = tid + i * THREADS, d = e / BN, k = e % BN;
            stage[i] = key0 + k < m ? __ldg(kt + int64_t(c0 + d) * m + key0 + k) : 0.0f;
        }
    };
    auto put = [&](int buf) {
#pragma unroll
        for (int i = 0; i < BK * BN / THREADS; ++i) ks[buf * BK * BN + tid + i * THREADS] = stage[i];
    };

    Row row[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) row[i] = {-CUDART_INF_F, 0.0f, 0.0f, 0.0f};
    float acc[8][8];

    const int tiles = (m + BN - 1) / BN, steps = tiles * (C / BK);
    fetch(0, 0);
    put(0);
    __syncthreads();
    int buf = 0;
    for (int step = 0; step < steps; ++step) {
        const int tile = step / (C / BK), chunk = step % (C / BK);
        if (chunk == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;
        }
        if (step + 1 < steps) {
            int next = step + 1;
            fetch((next / (C / BK)) * BN, (next % (C / BK)) * BK);
        }
        const float* qc = qs + chunk * BK * BM;
        const float* kc = ks + buf * BK * BN;
#pragma unroll
        for (int d = 0; d < BK; ++d) {
            float4 a0 = *reinterpret_cast<const float4*>(qc + d * BM + ty * 4);
            float4 a1 = *reinterpret_cast<const float4*>(qc + d * BM + 64 + ty * 4);
            float4 b0 = *reinterpret_cast<const float4*>(kc + d * BN + tx * 4);
            float4 b1 = *reinterpret_cast<const float4*>(kc + d * BN + 64 + tx * 4);
            float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            float b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        if (step + 1 < steps) put(buf ^ 1);
        __syncthreads();
        buf ^= 1;
        if (chunk == C / BK - 1) {  // the tile's scores are complete: fold them into the running softmax
            const int key0 = tile * BN;
            float2 val[8];
            bool ok[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int k = key0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + j - 4);
                ok[j] = k < m;
                val[j] = ok[j] ? __ldg(v + k) : make_float2(0.0f, 0.0f);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float peak = -CUDART_INF_F;
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    if (ok[j]) peak = fmaxf(peak, acc[i][j]);
                if (peak > row[i].m) {
                    float scale = __expf(row[i].m - peak);
                    row[i].s *= scale;
                    row[i].x *= scale;
                    row[i].y *= scale;
                    row[i].m = peak;
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (!ok[j]) continue;
                    float p = __expf(acc[i][j] - row[i].m);
                    row[i].s += p;
                    row[i].x = fmaf(p, val[j].x, row[i].x);
                    row[i].y = fmaf(p, val[j].y, row[i].y);
                }
            }
        }
    }
    // the 16 threads of a row are lanes tx = 0..15 of one half warp
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int d = 1; d < 16; d *= 2) {
            Row other = {
                __shfl_xor_sync(0xffffffff, row[i].m, d), __shfl_xor_sync(0xffffffff, row[i].s, d),
                __shfl_xor_sync(0xffffffff, row[i].x, d), __shfl_xor_sync(0xffffffff, row[i].y, d)
            };
            row[i] = merge(row[i], other);
        }
        int r = row0 + (i < 4 ? ty * 4 + i : 64 + ty * 4 + i - 4);
        if (tx == 0 && r < n) out[int64_t(batch) * n + r] = make_float2(row[i].x / row[i].s, row[i].y / row[i].s);
    }
}
