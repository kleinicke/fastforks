#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

// One block reads a 32-column x 128-row tile. Accumulate the two denominators
// together, visiting each logit once and writing just the partial sums.
extern "C" __global__ void denominators(const float* logits, const float* row_max, const float* col_max,
        float* row_parts, float* col_parts, int rows, int cols) {
    __shared__ float partial[8][32];
    int lane = threadIdx.x, warp = threadIdx.y;
    int col = blockIdx.x * 32 + lane, start = blockIdx.y * 128;
    float col_sum = 0.f, cm = col < cols ? col_max[col] : 0.f;
    for (int row = start + warp; row < rows && row < start + 128; row += 8) {
        float row_sum = 0.f;
        if (col < cols) {
            float x = logits[int64_t(row) * cols + col];
            row_sum = expf(x - row_max[row]);
            col_sum += expf(x - cm);
        }
        for (int s = 16; s; s /= 2) row_sum += __shfl_down_sync(0xffffffff, row_sum, s);
        if (!lane) row_parts[int64_t(row) * gridDim.x + blockIdx.x] = row_sum;
    }
    partial[warp][lane] = col_sum;
    __syncthreads();
    if (!warp && col < cols) {
        float sum = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += partial[w][lane];
        col_parts[int64_t(blockIdx.y) * cols + col] = sum;
    }
}

extern "C" __global__ void probabilities(float* logits, const float* row_max, const float* col_max,
        const float* row_sum, const float* col_sum, int cols, int64_t count) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += int64_t(gridDim.x) * blockDim.x) {
        int row = i / cols, col = i % cols;
        float x = logits[i];
        logits[i] = (expf(x - row_max[row]) / row_sum[row]) * (expf(x - col_max[col]) / col_sum[col]);
    }
}

// Each warp owns a row. Ballots retain all tied maxima in ascending column
// order. The counting pass provides offsets for an exactly sized result.
template<bool emit>
__device__ void select_row(const float* p, const float* row_max, const float* col_max,
        int64_t* counts, const int64_t* ends, int64_t* pairs, float* scores,
        float threshold, int rows, int cols) {
    int lane = threadIdx.x, row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    float peak = row_max[row];
    int total = 0;
    if (peak > threshold) {
        int64_t begin = emit && row ? ends[row - 1] : 0;
        for (int base = 0; base < cols; base += 32) {
            int col = base + lane;
            bool keep = col < cols && col_max[col] == peak && p[int64_t(row) * cols + col] == peak;
            unsigned votes = __ballot_sync(0xffffffff, keep);
            if (emit && keep) {
                int64_t i = begin + total + __popc(votes & ((1u << lane) - 1));
                pairs[2*i] = row;
                pairs[2*i + 1] = col;
                scores[i] = peak;
            }
            total += __popc(votes);
        }
    }
    if (!emit && !lane) counts[row] = total;
}

extern "C" __global__ void count_matches(const float* p, const float* row_max, const float* col_max,
        int64_t* counts, float threshold, int rows, int cols) {
    select_row<false>(p,row_max,col_max,counts,nullptr,nullptr,nullptr,threshold,rows,cols);
}
extern "C" __global__ void write_matches(const float* p, const float* row_max, const float* col_max,
        const int64_t* ends, int64_t* pairs, float* scores, float threshold, int rows, int cols) {
    select_row<true>(p,row_max,col_max,nullptr,ends,pairs,scores,threshold,rows,cols);
}

// LightGlue's assignment head without its (M + 1) x (N + 1) matrix. One block reads a 32-column x 128-row tile.
// `lse_parts`: each row's (max, sum exp(x - max)) over the tile's 32 columns and each column's over its 128 rows (an
// online sum), in one pass.
extern "C" __global__ void lse_parts(const float* x, float2* row_parts, float2* col_parts, int rows, int cols) {
    __shared__ float2 partial[8][32];
    int lane = threadIdx.x, warp = threadIdx.y;
    int col = blockIdx.x * 32 + lane, start = blockIdx.y * 128;
    float cm = -INFINITY, cs = 0.f;
    for (int row = start + warp; row < rows && row < start + 128; row += 8) {
        float v = col < cols ? x[int64_t(row) * cols + col] : -INFINITY;
        float m = v;
        for (int s = 16; s; s /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, s));
        float e = col < cols ? expf(v - m) : 0.f;
        for (int s = 16; s; s /= 2) e += __shfl_down_sync(0xffffffff, e, s);
        if (!lane) row_parts[int64_t(row) * gridDim.x + blockIdx.x] = make_float2(m, e);
        if (col < cols) {
            if (v > cm) {
                cs = cs * expf(cm - v) + 1.f;
                cm = v;
            } else {
                cs += expf(v - cm);
            }
        }
    }
    partial[warp][lane] = make_float2(cm, cs);
    __syncthreads();
    if (!warp && col < cols) {
        float m = -INFINITY, s = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, partial[w][lane].x);
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (partial[w][lane].y > 0.f) s += partial[w][lane].y * expf(partial[w][lane].x - m);
        }
        col_parts[int64_t(blockIdx.y) * cols + col] = make_float2(m, s);
    }
}

// `assign_maxima`: per tile, each row's maximum of 2 x - a[col] and each column's of 2 x - b[row] with its index (ties:
// the lower index).
__device__ __forceinline__ void keep_max(float& v, int& i, float ov, int oi) {
    if (ov > v || (ov == v && oi < i)) {
        v = ov;
        i = oi;
    }
}

extern "C" __global__ void assign_maxima(const float* x, const float* a, const float* b, float* row_val, int* row_idx,
        float* col_val, int* col_idx, int rows, int cols) {
    __shared__ float sv[8][32];
    __shared__ int si[8][32];
    int lane = threadIdx.x, warp = threadIdx.y;
    int col = blockIdx.x * 32 + lane, start = blockIdx.y * 128;
    float ac = col < cols ? a[col] : 0.f, cv = -INFINITY;
    int ci = 0x7fffffff;
    for (int row = start + warp; row < rows && row < start + 128; row += 8) {
        float v = -INFINITY;
        int vi = 0x7fffffff;
        if (col < cols) {
            float s2 = 2.f * x[int64_t(row) * cols + col];
            v = s2 - ac;
            vi = col;
            float c = s2 - b[row];
            if (c > cv) {  // rows ascend: the first maximum stays
                cv = c;
                ci = row;
            }
        }
        for (int s = 16; s; s /= 2) keep_max(v, vi, __shfl_xor_sync(0xffffffff, v, s), __shfl_xor_sync(0xffffffff, vi, s));
        if (!lane) {
            row_val[int64_t(row) * gridDim.x + blockIdx.x] = v;
            row_idx[int64_t(row) * gridDim.x + blockIdx.x] = vi;
        }
    }
    sv[warp][lane] = cv;
    si[warp][lane] = ci;
    __syncthreads();
    if (!warp && col < cols) {
        float v = sv[0][lane];
        int vi = si[0][lane];
        #pragma unroll
        for (int w = 1; w < 8; ++w) keep_max(v, vi, sv[w][lane], si[w][lane]);
        col_val[int64_t(blockIdx.y) * cols + col] = v;
        col_idx[int64_t(blockIdx.y) * cols + col] = vi;
    }
}

// LoFTR's linear attention inside its 5 x 5 fine windows, 8 heads of 16: with f = elu + 1,
// f(q) (sum f(k)^T v) / (f(q) sum f(k) + 1e-6). q, k, v, out: fp16 [windows, 25, 128], sums in float32. A block per window.
extern "C" __global__ void __launch_bounds__(128) window_attention(const half* q, const half* k, const half* v, half* out) {
    constexpr int T = 25, C = 128, D = 16;
    __shared__ __align__(16) half f[2][T][C];
    const int c = threadIdx.x, head = c / D * D;
    const int64_t first = int64_t(blockIdx.x) * T * C + c;
    auto feature = [](half h) { const float x = h; return __float2half_rn(x > 0.f ? x + 1.f : __expf(x)); };
    auto load = [&](int which, int t, float* row) {
        #pragma unroll
        for (int g = 0; g < D; g += 8) {
            const uint4 raw = *reinterpret_cast<const uint4*>(f[which][t] + head + g);
            const half* h = reinterpret_cast<const half*>(&raw);
            #pragma unroll
            for (int e = 0; e < 8; ++e) row[g + e] = h[e];
        }
    };
    for (int t = 0; t < T; ++t) {
        f[0][t][c] = feature(q[first + t * C]);
        f[1][t][c] = feature(k[first + t * C]);
    }
    __syncthreads();
    float kv[D] = {}, sum[D] = {}, row[D];
    for (int t = 0; t < T; ++t) {
        const float x = v[first + t * C];
        load(1, t, row);
        #pragma unroll
        for (int e = 0; e < D; ++e) { kv[e] += row[e] * x; sum[e] += row[e]; }
    }
    for (int t = 0; t < T; ++t) {
        float num = 0.f, den = 1e-6f;
        load(0, t, row);
        #pragma unroll
        for (int e = 0; e < D; ++e) { num += row[e] * kv[e]; den += row[e] * sum[e]; }
        out[first + t * C] = __float2half_rn(num / den);
    }
}
