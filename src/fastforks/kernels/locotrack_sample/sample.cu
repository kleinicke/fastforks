#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

// Match grid_sample's align_corners=False coordinates, zero padding and
// accumulation order. The following correlation consumes the samples in fp16.
// round: the normalized coordinates in fp16, as grid_sample on an fp16 grid.
template <bool round>
__device__ inline float raster(float pixel, int size, int offset) {
    const float cell = pixel * (size / 256.f) + offset;
    float normalized = 2.f * (cell / size) - 1.f;
    if constexpr (round)
        normalized = __half2float(__float2half_rn(normalized));
    return ((normalized + 1.f) * size - 1.f) * .5f;
}

template <typename T, bool round>
__device__ void sample(const T* grid, const float* points, half* output,
                       int t, int h, int w, int c, int n,
                       int64_t sb, int64_t st, int64_t sy, int64_t sx, int64_t sc, int64_t count) {
    const int offset = blockIdx.x * blockDim.y + threadIdx.y;
    if (offset >= 49) return;
    for (int64_t point = blockIdx.y; point < count; point += gridDim.y) {
        const float x = raster<round>(points[2 * point], w, offset % 7 - 3);
        const float y = raster<round>(points[2 * point + 1], h, offset / 7 - 3);
        const T* frame_base = grid + point / t / n * sb + point % t * st;
        for (int channel = threadIdx.x; channel < c; channel += blockDim.x) {
            float sum = 0.f;
            if (x > -1.f && x < w && y > -1.f && y < h) {
                const int ix = __float2int_rd(x), iy = __float2int_rd(y);
                const T* frame = frame_base + channel * sc;
                #pragma unroll
                for (int dy = 0; dy < 2; ++dy) {
                    #pragma unroll
                    for (int dx = 0; dx < 2; ++dx) {
                        if (unsigned(ix + dx) < unsigned(w) && unsigned(iy + dy) < unsigned(h)) {
                            const float wx = dx ? x - ix : ix + 1 - x;
                            const float wy = dy ? y - iy : iy + 1 - y;
                            sum = fmaf(float(frame[(iy + dy) * sy + (ix + dx) * sx]), wx * wy, sum);
                        }
                    }
                }
            }
            output[(point * 49 + offset) * c + channel] = __float2half_rn(sum);
        }
    }
}

#define ENTRY(name, T, round) \
extern "C" __global__ void name(const T* grid, const float* points, half* output, \
        int t, int h, int w, int c, int n, int64_t sb, int64_t st, int64_t sy, \
        int64_t sx, int64_t sc, int64_t count) { \
    sample<T, round>(grid, points, output, t, h, w, c, n, sb, st, sy, sx, sc, count); \
}

ENTRY(sample_float, float, false)
ENTRY(sample_half, half, true)
ENTRY(sample_half_xy32, half, false)

// LocoTrack's initial estimate of one (frame, query) pair in one block: the 32 x 32 cost bilinearly upsampled to
// 64 x 64 (align_corners=False, fp32), the per-channel mean / max / min of [upsampled, 64 x 64 cost], the 3 x 3 SAME
// conv of both (fp16 inputs and output, fp32 accumulation), softmax(20 x) and its mean within 5 cells of the argmax.
// Matches the fp16 autocast torch path; maps are (t, b * n) ordered, points are written as [b * n, t, 2].
constexpr int HI = 64, LO = 32, THREADS = 256;

__device__ inline void block_reduce3(float& a, float& b, float& c, int op_a, int op_b, int op_c, float* scratch) {
    // op 0 = sum, 1 = max, 2 = min; scratch holds 3 * 8 floats
    auto apply = [](float x, float y, int op) { return op == 0 ? x + y : op == 1 ? fmaxf(x, y) : fminf(x, y); };
    for (int s = 16; s > 0; s >>= 1) {
        a = apply(a, __shfl_xor_sync(0xffffffffu, a, s), op_a);
        b = apply(b, __shfl_xor_sync(0xffffffffu, b, s), op_b);
        c = apply(c, __shfl_xor_sync(0xffffffffu, c, s), op_c);
    }
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    __syncthreads();
    if (lane == 0) { scratch[warp] = a; scratch[8 + warp] = b; scratch[16 + warp] = c; }
    __syncthreads();
    a = scratch[0]; b = scratch[8]; c = scratch[16];
    for (int i = 1; i < THREADS / 32; ++i) {
        a = apply(a, scratch[i], op_a); b = apply(b, scratch[8 + i], op_b); c = apply(c, scratch[16 + i], op_c);
    }
}

extern "C" __global__ void __launch_bounds__(THREADS) initial_heat(
        const half* cost_hi, const half* cost_lo, const float* weight, float* points, float* stats, int t, int bn) {
    __shared__ float lo[LO * LO], up[HI * HI], hi[HI * HI], scratch[24];
    __shared__ int arg_scratch[8];
    const int map = blockIdx.x, tid = threadIdx.x;
    const half* src_hi = cost_hi + (int64_t)map * HI * HI;
    const half* src_lo = cost_lo + (int64_t)map * LO * LO;
    for (int i = tid; i < LO * LO; i += THREADS) lo[i] = __half2float(src_lo[i]);
    for (int i = tid; i < HI * HI; i += THREADS) hi[i] = __half2float(src_hi[i]);
    __syncthreads();
    float sum_u = 0.f, sum_h = 0.f, max_u = -INFINITY, max_h = -INFINITY, min_u = INFINITY, min_h = INFINITY;
    for (int i = tid; i < HI * HI; i += THREADS) {
        const int y = i / HI, x = i % HI;
        const float sy = fmaxf(.5f * (y + .5f) - .5f, 0.f), sx = fmaxf(.5f * (x + .5f) - .5f, 0.f);
        const int y0 = (int)sy, x0 = (int)sx;
        const int yp = y0 < LO - 1 ? 1 : 0, xp = x0 < LO - 1 ? 1 : 0;
        const float ly1 = sy - y0, ly0 = 1.f - ly1, lx1 = sx - x0, lx0 = 1.f - lx1;
        const float* row = lo + y0 * LO + x0;
        const float v = ly0 * (lx0 * row[0] + lx1 * row[xp]) + ly1 * (lx0 * row[yp * LO] + lx1 * row[yp * LO + xp]);
        up[i] = v;
        sum_u += v; max_u = fmaxf(max_u, v); min_u = fminf(min_u, v);
        const float h = hi[i];
        sum_h += h; max_h = fmaxf(max_h, h); min_h = fminf(min_h, h);
    }
    block_reduce3(sum_u, max_u, min_u, 0, 1, 2, scratch);
    block_reduce3(sum_h, max_h, min_h, 0, 1, 2, scratch);
    if (tid == 0) {
        float* s = stats + (int64_t)map * 6;
        s[0] = sum_u / (HI * HI); s[1] = sum_h / (HI * HI); s[2] = max_u; s[3] = max_h; s[4] = min_u; s[5] = min_h;
    }
    // 3 x 3 conv, zero padding 1; the upsampled cost enters as fp16 (autocast), the output is rounded to fp16
    float w[18];
    #pragma unroll
    for (int i = 0; i < 18; ++i) w[i] = weight[i];
    const float bias = weight[18];
    float pos[HI * HI / THREADS];
    float best = -INFINITY;
    int best_i = 0;
    #pragma unroll
    for (int k = 0; k < HI * HI / THREADS; ++k) {
        const int i = tid + k * THREADS, y = i / HI, x = i % HI;
        float acc = 0.f;
        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            const int yy = y + ky - 1;
            if (unsigned(yy) >= unsigned(HI)) continue;
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                const int xx = x + kx - 1;
                if (unsigned(xx) >= unsigned(HI)) continue;
                acc = fmaf(__half2float(__float2half_rn(up[yy * HI + xx])), w[ky * 3 + kx], acc);
                acc = fmaf(hi[yy * HI + xx], w[9 + ky * 3 + kx], acc);
            }
        }
        const float p = __half2float(__float2half_rn(acc + bias)) * 20.f;
        pos[k] = p;
        if (p > best) { best = p; best_i = i; }  // ascending i per thread: the first maximum
    }
    // block argmax (first index of the maximum)
    for (int s = 16; s > 0; s >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, s);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, s);
        if (ob > best || (ob == best && oi < best_i)) { best = ob; best_i = oi; }
    }
    __syncthreads();
    if (tid % 32 == 0) { scratch[tid / 32] = best; arg_scratch[tid / 32] = best_i; }
    __syncthreads();
    best = scratch[0]; best_i = arg_scratch[0];
    for (int i = 1; i < THREADS / 32; ++i)
        if (scratch[i] > best || (scratch[i] == best && arg_scratch[i] < best_i)) { best = scratch[i]; best_i = arg_scratch[i]; }
    float total = 0.f;
    #pragma unroll
    for (int k = 0; k < HI * HI / THREADS; ++k) {
        pos[k] = expf(pos[k] - best);
        total += pos[k];
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < HI * HI / THREADS; ++k) up[tid + k * THREADS] = pos[k];
    float dummy0 = 0.f, dummy1 = 0.f;
    block_reduce3(total, dummy0, dummy1, 0, 0, 0, scratch);  // also syncs the up[] writes
    // soft argmax: heat-weighted mean of the cell centres within 5 cells of the argmax cell
    const int cy = best_i / HI, cx = best_i % HI;
    float wx = 0.f, wy = 0.f, ws = 0.f;
    if (tid < 121) {
        const int dy = tid / 11 - 5, dx = tid % 11 - 5, y = cy + dy, x = cx + dx;
        if (dx * dx + dy * dy < 25 && unsigned(y) < unsigned(HI) && unsigned(x) < unsigned(HI)) {
            const float heat = up[y * HI + x] / total;
            wx = (x + .5f) * heat; wy = (y + .5f) * heat; ws = heat;
        }
    }
    block_reduce3(wx, wy, ws, 0, 0, 0, scratch);
    if (tid == 0) {
        const int ti = map / bn, q = map % bn;
        float* out = points + ((int64_t)q * t + ti) * 2;
        const float norm = fmaxf(ws, 1e-12f);
        out[0] = wx / norm * (256.f / HI);
        out[1] = wy / norm * (256.f / HI);
    }
}

// GroupNorm + ReLU of CMDTop's fp16 maps, one warp per (sample, group), float32 statistics (two passes over the
// warp's registers) and fp16 output, like F.group_norm (fused scale / shift) followed by relu_. A sample holds
// `a * c * b` values with the channel as the middle index: (c, h * w) maps are a = 1, the row-split first conv
// writes (h, c, w). In place (`y` may be `x`): each lane writes only the values it read.
constexpr int GN_MAX = 8;  // values per lane: groups of up to 256 values

extern "C" __global__ void __launch_bounds__(256) group_norm_relu(
        const half* x, const half* gamma, const half* beta, half* y,
        int64_t samples, int groups, int a, int c, int b, float eps) {
    const int64_t warp = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (warp >= samples * groups) return;
    const int64_t sample = warp / groups;
    const int g = warp % groups, cg = c / groups, inner = cg * b, count = a * inner;
    const int64_t base = sample * a * c * b + int64_t(g) * inner;
    float v[GN_MAX];
    int64_t at[GN_MAX];
    float sum = 0.f;
    #pragma unroll
    for (int k = 0; k < GN_MAX; ++k) {
        const int j = lane + 32 * k;
        v[k] = 0.f;
        at[k] = -1;
        if (j < count) {
            at[k] = base + int64_t(j / inner) * c * b + j % inner;
            v[k] = __half2float(x[at[k]]);
            sum += v[k];
        }
    }
    #pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float mean = sum / count;
    float sq = 0.f;
    #pragma unroll
    for (int k = 0; k < GN_MAX; ++k)
        if (at[k] >= 0) sq += (v[k] - mean) * (v[k] - mean);
    #pragma unroll
    for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    const float rstd = rsqrtf(sq / count + eps);
    #pragma unroll
    for (int k = 0; k < GN_MAX; ++k) {
        if (at[k] < 0) continue;
        const int ch = g * cg + (lane + 32 * k) % inner / b;
        const float scale = rstd * __half2float(gamma[ch]);
        const float shift = __half2float(beta[ch]) - mean * scale;
        y[at[k]] = __float2half_rn(fmaxf(v[k] * scale + shift, 0.f));
    }
}
