// `match.cu` for AMD GPUs, on the matrix instructions of RDNA 3 (`../hip/wmma.h`): a block is 4 waves with 32 queries each, which
// they keep in registers. Each wave loads 16 of 64 keys to shared memory, for all four.
#include "wmma.h"

#define CONSTANT const __attribute__((address_space(4)))  // read by scalar loads: the index is that of the whole wave

constexpr int C = 128, CT = C / 16;    // feature channels
constexpr int MM = 2, WAVES = 4;       // tiles of 16 queries a wave
constexpr float LOWEST = -1e30f;

DEVICE float ex2(float v) { return __builtin_amdgcn_exp2f(v); }

struct Row {
    float m, s, x, y;  // the largest score so far, and sums relative to it
};

// q: [B, N, C], k: [B, M, C] float16, v: [B, M] float2, out: [B, N] float2. Grid (ceil(N / 128), B), 128 threads.
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(32 * WAVES, 32 * WAVES))) void match_half(
    const __half* q, const __half* k, const float2* v, float2* out, int n, int m, float scale) {
    __shared__ __align__(16) __half tiles[WAVES * CT * 256];
    SHARED Aligned16* stage = (SHARED Aligned16*)(SHARED char*)tiles;
    const int lane = threadIdx.x & 15, wave = threadIdx.x >> 5, batch = blockIdx.y;
    const int row0 = (blockIdx.x * WAVES + wave) * MM * 16 + lane;
    const float to_exp = scale * 1.4426950408889634f;  // log2(e)
    const Global keys = (Global)k + (int64_t)batch * m * C;
    CONSTANT float* values = (CONSTANT float*)(v + (int64_t)batch * m);
    out += (int64_t)batch * n;
    Half16 query[MM][CT];
    Row row[MM];
#pragma unroll
    for (int i = 0; i < MM; ++i) {
        row[i] = {LOWEST, 0.f, 0.f, 0.f};
#pragma unroll
        for (int c = 0; c < CT; ++c)
            query[i][c] = *(GLOBAL Aligned16*)((Global)q + ((int64_t)batch * n + min(row0 + i * 16, n - 1)) * C + c * 16);
    }
    for (int key = 0; key < m; key += 16) {
        const int slot = key / 16 % WAVES;
        if (slot == 0) {
            const Global from = keys + (int64_t)min(key + wave * 16 + lane, m - 1) * C;
            Half16 mine[CT];
#pragma unroll
            for (int c = 0; c < CT; ++c) mine[c] = *(GLOBAL Aligned16*)(from + c * 16);
            __syncthreads();
            if (!upper())
#pragma unroll
                for (int c = 0; c < CT; ++c) stage[(wave * CT + c) * 16 + lane] = mine[c];
            __syncthreads();
        }
        Float8 score[MM];  // of the lane's query and the keys key + 2 e + upper()
#pragma unroll
        for (int i = 0; i < MM; ++i) score[i] = Float8{};
#pragma unroll
        for (int c = 0; c < CT; ++c) {
            const Half16 kt = stage[(slot * CT + c) * 16 + lane];
#pragma unroll
            for (int i = 0; i < MM; ++i) score[i] = multiply(kt, query[i][c], score[i]);
        }
        float one[8], vx[8], vy[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int a = min(key + 2 * e, m - 1), b = min(key + 2 * e + 1, m - 1);
            one[e] = in_upper(key + 2 * e + 1 < m ? 1.f : 0.f, key + 2 * e < m ? 1.f : 0.f);
            vx[e] = in_upper((float)values[2 * b], (float)values[2 * a]);
            vy[e] = in_upper((float)values[2 * b + 1], (float)values[2 * a + 1]);
        }
#pragma unroll
        for (int i = 0; i < MM; ++i) {
            float s[8], peak = row[i].m;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                s[e] = one[e] != 0.f ? score[i][e] * to_exp : LOWEST;
                peak = fmaxf(peak, s[e]);
            }
            const float keep = ex2(row[i].m - peak);
            row[i] = {peak, row[i].s * keep, row[i].x * keep, row[i].y * keep};
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float p = ex2(s[e] - peak) * one[e];
                row[i].s += p, row[i].x = fmaf(p, vx[e], row[i].x), row[i].y = fmaf(p, vy[e], row[i].y);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < MM; ++i) {
        const Row a = row[i], b = {opposite(a.m), opposite(a.s), opposite(a.x), opposite(a.y)};
        const float peak = fmaxf(a.m, b.m), ea = ex2(a.m - peak), eb = ex2(b.m - peak), sum = a.s * ea + b.s * eb;
        const int r = row0 + i * 16;
        if (!upper() && r < n) out[r] = make_float2((a.x * ea + b.x * eb) / sum, (a.y * ea + b.y * eb) / sum);
    }
}
