#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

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
