// Sampled attention between many tokens: which keys a cluster of queries reads, and the attention over them.
// Tokens come in views of `tokens`, the first `special` of which are read by every cluster and never drawn.
#include <cuda_fp16.h>
#include <stdint.h>
#include "tensor_core.h"

namespace {

constexpr int THREADS = 128, WARPS = THREADS / 32, RUN = 4;  // RUN: keys in a row that a thread takes at once
constexpr int BITS = 22;  // of probabilities in fixed point: RUN * THREADS of them and a rest below 1 fit 32 bits
constexpr uint32_t ONE = 1u << BITS;

__device__ __forceinline__ float block_sum(float x) {
    __shared__ float sums[WARPS];
#pragma unroll
    for (int d = 16; d; d >>= 1) x += __shfl_down_sync(~0u, x, d);
    if ((threadIdx.x & 31) == 0) sums[threadIdx.x >> 5] = x;
    __syncthreads();
    x = 0.f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) x += sums[w];
    __syncthreads();
    return x;
}

// The probabilities min(1, exp(score - t)) of the keys j ... j + RUN - 1 in a row of scores; 0 for special tokens and past
// the end.
__device__ __forceinline__ void chances(float* p, const __half* row, int j, int n, int tokens, int special, float t) {
    int at = j % tokens;
#pragma unroll
    for (int i = 0; i < RUN; ++i) {
        p[i] = j + i < n && at >= special ? fminf(__expf(__half2float(row[j + i]) - t), 1.f) : 0.f;
        at = at + 1 == tokens ? 0 : at + 1;
    }
}

constexpr float LOG2E = 1.4426950408889634f;

__device__ __forceinline__ float exp2_fast(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// 8 halves `chunk` of row `row` of a tile of 64 columns, swizzled so that `load4` meets no bank twice
template <class T>
__device__ __forceinline__ T* cell(T* tile, int row, int chunk) {
    return tile + row * 64 + ((chunk ^ (row & 7)) << 3);
}

__device__ __forceinline__ void load4(uint32_t* r, const __half* p, bool transposed) {
    const uint32_t at = (uint32_t)__cvta_generic_to_shared(p);
    if (transposed)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
}

}  // namespace

// scores [centres, n]: each column's largest score - half[centre] and its centre.
extern "C" __global__ void __launch_bounds__(256) nearest(const __half* scores, const float* half, float* best, int* index,
                                                          int centres, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float top = -INFINITY;
    int at = 0;
    for (int c = 0; c < centres; ++c) {
        const float s = __half2float(scores[(int64_t)c * n + i]) - half[c];
        if (s > top) {
            top = s;
            at = c;
        }
    }
    best[i] = top;
    index[i] = at;
}

// One block per row: out[row] = number of keys with probability 1, sum of the other probabilities.
extern "C" __global__ void __launch_bounds__(THREADS) measure(const __half* scores, const float* t, float2* out, int n,
                                                              int tokens, int special) {
    const int row = blockIdx.x;
    const __half* s = scores + (int64_t)row * n;
    const float limit = t[row];
    float sure = 0.f, tail = 0.f;
    for (int j = threadIdx.x * RUN; j < n; j += THREADS * RUN) {
        float p[RUN];
        chances(p, s, j, n, tokens, special, limit);
#pragma unroll
        for (int i = 0; i < RUN; ++i) {
            sure += p[i] >= 1.f ? 1.f : 0.f;
            tail += p[i] >= 1.f ? 0.f : p[i];
        }
    }
    sure = block_sum(sure);
    tail = block_sum(tail);
    if (threadIdx.x == 0) out[row] = make_float2(sure, tail);
}

// Systematic sampling, one block per row: key j is drawn where the running sum of the probabilities passes
// start / 2^BITS + a whole number (0 < start < 2^BITS). index / weight [rows, slots]: the drawn keys in order, then all
// special tokens, and -log2(probability), 0 only for certain ones. gap [rows, n]: probability - drawn of the keys that
// are not certain. stats[row]: keys in the list, those of them that were not certain, sum of the gaps.
extern "C" __global__ void __launch_bounds__(THREADS) draw(const __half* scores, const float* t, const int* start,
                                                           int* index, float* weight, __half* gap, float* stats, int n,
                                                           int tokens, int special, int slots, int specials) {
    __shared__ uint32_t sums[WARPS];
    const int row = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const __half* s = scores + (int64_t)row * n;
    gap += (int64_t)row * n;
    index += (int64_t)row * slots;
    weight += (int64_t)row * slots;
    const float limit = t[row];
    uint32_t rest = ONE - (uint32_t)start[row];
    int drawn = 0;
    float mass = 0.f, uncertain = 0.f;
    for (int first = 0; first < n; first += THREADS * RUN) {
        const int j = first + threadIdx.x * RUN;
        float p[RUN];
        uint32_t fixed[RUN], sum = 0;
        chances(p, s, j, n, tokens, special, limit);
#pragma unroll
        for (int i = 0; i < RUN; ++i) sum += fixed[i] = (uint32_t)(p[i] * (float)ONE + 0.5f);
        const uint32_t own = sum;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const uint32_t other = __shfl_up_sync(~0u, sum, d);
            if (lane >= d) sum += other;
        }
        if (lane == 31) sums[warp] = sum;
        __syncthreads();
        uint32_t total = rest, before = rest + sum - own;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            if (w < warp) before += sums[w];
            total += sums[w];
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < RUN; ++i) {
            const uint32_t after = before + fixed[i];
            const bool hit = (after >> BITS) > (before >> BITS), tail = p[i] < 1.f;
            const int slot = drawn + (int)(before >> BITS);
            before = after;
            if (hit && slot < slots - specials) {
                index[slot] = j + i;
                weight[slot] = tail ? fmaxf(-__log2f(p[i]), 1e-6f) : 0.f;
            }
            if (j + i < n) {
                const float g = tail ? p[i] - (hit ? 1.f : 0.f) : 0.f;
                gap[j + i] = __float2half(g);
                mass += g;
                uncertain += tail && hit ? 1.f : 0.f;
            }
        }
        drawn += (int)(total >> BITS);
        rest = total & (ONE - 1);
    }
    mass = block_sum(mass);
    uncertain = block_sum(uncertain);
    const int all = min(drawn, slots - specials) + specials;
    for (int j = threadIdx.x; j < specials; j += THREADS) {
        index[all - specials + j] = j / special * tokens + j % special;
        weight[all - specials + j] = 0.f;
    }
    if (threadIdx.x == 0) {
        stats[3 * row] = (float)all;
        stats[3 * row + 1] = uncertain;
        stats[3 * row + 2] = mass;
    }
}

// Flash attention (as flash_hacc.cu's flash64: scores and each tile's P V sum in fp16, P <= 1 / 8, the rest in fp32) of
// the queries order[first[row] ... + size[row]] over the keys index[row] with log2 weights added to their scores.
// Block (x, row): 64 queries. The keys that were not certain stand for all such keys: the realised gaps of the
// probabilities and values, per such key `mass` [rows] and `shift` [rows, 64], are added by their share of the softmax.
// q, k, v, o: one head's tokens of 64 values, `sq` ... halves apart.
extern "C" __global__ void __launch_bounds__(THREADS, 3)
    attend(const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,
           __half* __restrict__ o, const int* __restrict__ order, const int* __restrict__ first,
           const int* __restrict__ size, const int* __restrict__ index, const float* __restrict__ weight,
           const float* __restrict__ stats, const float* __restrict__ mass, const float* __restrict__ shift, int64_t sq,
           int64_t sk, int64_t sv, int64_t so, int slots) {
    constexpr int ROWS = 64, CHUNKS = 8, STAGE = 2 * ROWS * 64 + 2 * ROWS;  // K, V, weights of 64 keys
    __shared__ __align__(128) __half smem[2 * STAGE];
    const int row = blockIdx.y, q0 = blockIdx.x * ROWS, nq = size[row], nk = (int)stats[3 * row];
    if (q0 >= nq) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    order += first[row];
    index += (int64_t)row * slots;
    weight += (int64_t)row * slots;

    for (int i = tid; i < ROWS * CHUNKS; i += THREADS) {
        const int r = i / CHUNKS, c = i % CHUNKS;
        const bool ok = q0 + r < nq;
        cp16(cell(smem, r, c), q + (ok ? order[q0 + r] : 0) * sq + c * 8, ok);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();
    uint32_t qf[4][4];
#pragma unroll
    for (int s = 0; s < 4; ++s) load4(qf[s], cell(smem, warp * 16 + (lane & 15), 2 * s + (lane >> 4)), false);
    __syncthreads();

    // the tokens a thread copies, read one tile ahead: an index is there when its copy starts
    struct Ids {
        int at[4];
    };
    auto ids = [&](int tile) {
        Ids t;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = tile * ROWS + 16 * i + tid / CHUNKS;
            t.at[i] = j < nk ? index[j] : -1;
        }
        return t;
    };
    auto load = [&](int tile, const Ids& t) {
        __half* to = smem + (tile & 1) * STAGE;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = 16 * i + tid / CHUNKS, c = tid % CHUNKS;
            const bool ok = t.at[i] >= 0;
            const int64_t at = ok ? t.at[i] : 0;
            cp16(cell(to, r, c), k + at * sk + c * 8, ok);
            cp16(cell(to + ROWS * 64, r, c), v + at * sv + c * 8, ok);
        }
        if (tid < ROWS) cp4(to + 2 * ROWS * 64 + 2 * tid, weight + min(tile * ROWS + tid, nk - 1), true);
        cp_commit();
    };

    float sum[8][4] = {}, top[2] = {-1e30f, -1e30f}, total[2] = {}, open[2] = {};  // open: of the keys not certain
    const int tiles = (nk + ROWS - 1) / ROWS;
    Ids next = ids(0);
    load(0, next);
    next = ids(1);
    for (int t = 0; t < tiles; ++t) {
        cp_wait<0>();
        __syncthreads();
        const __half* ks = smem + (t & 1) * STAGE;
        const __half* vs = ks + ROWS * 64;
        const float* w = (const float*)(vs + ROWS * 64);
        if (t + 1 < tiles) {
            load(t + 1, next);
            next = ids(t + 2);
        }
        uint32_t s16[8][2] = {};
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t b[4];
                load4(b, cell(ks, n * 8 + (lane & 7), 4 * j + (lane >> 3)), false);
                mma16816(s16[n], qf[2 * j], b[0], b[1]);
                mma16816(s16[n], qf[2 * j + 1], b[2], b[3]);
            }
        float s[8][4], now[2] = {top[0], top[1]};
        float2 ws[8];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int j = n * 8 + 2 * (lane & 3);
            ws[n] = make_float2(w[j], w[j + 1]);
            const float2 a = __half22float2(*(const __half2*)&s16[n][0]), b = __half22float2(*(const __half2*)&s16[n][1]);
            const float x = t * ROWS + j < nk ? 0.f : -INFINITY, y = t * ROWS + j + 1 < nk ? 0.f : -INFINITY;
            s[n][0] = a.x * LOG2E + ws[n].x + x;
            s[n][1] = a.y * LOG2E + ws[n].y + y;
            s[n][2] = b.x * LOG2E + ws[n].x + x;
            s[n][3] = b.y * LOG2E + ws[n].y + y;
            now[0] = fmaxf(now[0], fmaxf(s[n][0], s[n][1]));
            now[1] = fmaxf(now[1], fmaxf(s[n][2], s[n][3]));
        }
        float keep[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            now[r] = fmaxf(now[r], __shfl_xor_sync(~0u, now[r], 1));
            now[r] = fmaxf(now[r], __shfl_xor_sync(~0u, now[r], 2));
            keep[r] = exp2_fast(top[r] - now[r]);
            top[r] = now[r];
            total[r] *= keep[r];
            open[r] *= keep[r];
        }
        uint32_t p[8][2];
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const float x = exp2_fast(s[n][2 * r] - now[r] - 3.f), y = exp2_fast(s[n][2 * r + 1] - now[r] - 3.f);
                total[r] += x + y;
                open[r] += (ws[n].x > 0.f ? x : 0.f) + (ws[n].y > 0.f ? y : 0.f);
                const __half2 h = __floats2half2_rn(x, y);
                p[n][r] = *(const uint32_t*)&h;
            }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t part[2][2] = {};
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                uint32_t b[4];
                const int mat = lane >> 3;
                load4(b, cell(vs, n * 16 + (mat & 1) * 8 + (lane & 7), 2 * j + (mat >> 1)), true);
                const uint32_t a[4] = {p[2 * n][0], p[2 * n][1], p[2 * n + 1][0], p[2 * n + 1][1]};
                mma16816(part[0], a, b[0], b[1]);
                mma16816(part[1], a, b[2], b[3]);
            }
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const float2 a = __half22float2(*(const __half2*)&part[u][0]), b = __half22float2(*(const __half2*)&part[u][1]);
                float* d = sum[2 * j + u];
                d[0] = d[0] * keep[0] + a.x;
                d[1] = d[1] * keep[0] + a.y;
                d[2] = d[2] * keep[1] + b.x;
                d[3] = d[3] * keep[1] + b.y;
            }
        }
    }

    const float* add = shift + 64 * row;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int d = 1; d < 4; d <<= 1) {
            total[r] += __shfl_xor_sync(~0u, total[r], d);
            open[r] += __shfl_xor_sync(~0u, open[r], d);
        }
        const int i = q0 + warp * 16 + (lane >> 2) + 8 * r;
        if (i >= nq) continue;
        const float inv = 1.f / (total[r] + open[r] * mass[row]);
        __half2* to = (__half2*)(o + order[i] * so);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int c = n * 8 + 2 * (lane & 3);
            to[c / 2] = __floats2half2_rn((sum[n][2 * r] + open[r] * add[c]) * inv, (sum[n][2 * r + 1] + open[r] * add[c + 1]) * inv);
        }
    }
}
