#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

// Match grid_sample's align_corners=False coordinates, zero padding and
// accumulation order. The following correlation consumes the samples in fp16.
// round: the normalized coordinates in fp16, as grid_sample on an fp16 grid.
template <bool round>
__device__ inline float raster(float pixel, int size, int offset) {
    const float cell = __fmaf_rn(pixel, size / 256.f, (float)offset);  // one rounding in every kernel (no hoisted product)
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

// sample<half, false> with 8 channels (16 bytes) a thread: channels contiguous (sc = 1), c, sy, sx multiples of 8 and
// the grid 16-byte aligned (the wrapper checks). The same products and fmaf order per channel: bit-identical.
__device__ __forceinline__ void sample_half8(const half* grid, const float* points, half* output, int t, int h, int w,
                                            int c, int n, int64_t sb, int64_t st, int64_t sy, int64_t sx,
                                            int64_t count) {
    const int offset = blockIdx.x * blockDim.y + threadIdx.y;
    if (offset >= 49) return;
    const int c8 = c / 8;
    for (int64_t point = blockIdx.y; point < count; point += gridDim.y) {
        const float x = raster<false>(points[2 * point], w, offset % 7 - 3);
        const float y = raster<false>(points[2 * point + 1], h, offset / 7 - 3);
        const half* frame_base = grid + point / t / n * sb + point % t * st;
        const bool inside = x > -1.f && x < w && y > -1.f && y < h;
        const int ix = inside ? __float2int_rd(x) : 0, iy = inside ? __float2int_rd(y) : 0;
        for (int v = threadIdx.x; v < c8; v += blockDim.x) {
            float sum[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) sum[k] = 0.f;
            if (inside) {
                #pragma unroll
                for (int dy = 0; dy < 2; ++dy) {
                    #pragma unroll
                    for (int dx = 0; dx < 2; ++dx) {
                        if (unsigned(ix + dx) < unsigned(w) && unsigned(iy + dy) < unsigned(h)) {
                            const float wx = dx ? x - ix : ix + 1 - x;
                            const float wy = dy ? y - iy : iy + 1 - y;
                            const float wxy = wx * wy;
                            const uint4 raw = *reinterpret_cast<const uint4*>(
                                frame_base + (iy + dy) * sy + (ix + dx) * sx + v * 8);
                            const half* hv = reinterpret_cast<const half*>(&raw);
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) sum[k] = fmaf(float(hv[k]), wxy, sum[k]);
                        }
                    }
                }
            }
            uint4 packed;
            half* ov = reinterpret_cast<half*>(&packed);
            #pragma unroll
            for (int k = 0; k < 8; ++k) ov[k] = __float2half_rn(sum[k]);
            *reinterpret_cast<uint4*>(output + (point * 49 + offset) * c + v * 8) = packed;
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
extern "C" __global__ void sample_half8_xy32(const half* grid, const float* points, half* output, int t, int h, int w,
                                             int c, int n, int64_t sb, int64_t st, int64_t sy, int64_t sx, int64_t sc,
                                             int64_t count) {
    sample_half8(grid, points, output, t, h, w, c, n, sb, st, sy, sx, count);
}

// sample_half8_xy32 with the block's 256 threads over a point's (offset, 8-channel vector) pairs: the (offset, vector)
// = (threadIdx.y, threadIdx.x) blocks leave 24 / 16 of 32 lanes idle at 64 / 128 channels (Orin: each of LocoTrack's
// three neighbourhood calls took 1.15 ms at 64, 128 and 256 channels alike). Same per-channel math: bit-identical.
// grid (1, points), block (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) sample_half8d_xy32(const half* grid, const float* points,
                                                                      half* output, int t, int h, int w, int c, int n,
                                                                      int64_t sb, int64_t st, int64_t sy, int64_t sx,
                                                                      int64_t sc, int64_t count) {
    const int c8 = c / 8, items = 49 * c8;
    for (int64_t point = blockIdx.y; point < count; point += gridDim.y) {
        const float px = points[2 * point], py = points[2 * point + 1];
        const half* frame_base = grid + point / t / n * sb + point % t * st;
        for (int e = threadIdx.x; e < items; e += blockDim.x) {
            const int offset = e / c8, v = e - offset * c8;
            const float x = raster<false>(px, w, offset % 7 - 3);
            const float y = raster<false>(py, h, offset / 7 - 3);
            const bool inside = x > -1.f && x < w && y > -1.f && y < h;
            const int ix = inside ? __float2int_rd(x) : 0, iy = inside ? __float2int_rd(y) : 0;
            float sum[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) sum[k] = 0.f;
            if (inside) {
                #pragma unroll
                for (int dy = 0; dy < 2; ++dy) {
                    #pragma unroll
                    for (int dx = 0; dx < 2; ++dx) {
                        if (unsigned(ix + dx) < unsigned(w) && unsigned(iy + dy) < unsigned(h)) {
                            const float wx = dx ? x - ix : ix + 1 - x;
                            const float wy = dy ? y - iy : iy + 1 - y;
                            const float wxy = wx * wy;
                            const uint4 raw = *reinterpret_cast<const uint4*>(
                                frame_base + (iy + dy) * sy + (ix + dx) * sx + v * 8);
                            const half* hv = reinterpret_cast<const half*>(&raw);
                            #pragma unroll
                            for (int k = 0; k < 8; ++k) sum[k] = fmaf(float(hv[k]), wxy, sum[k]);
                        }
                    }
                }
            }
            uint4 packed;
            half* ov = reinterpret_cast<half*>(&packed);
            #pragma unroll
            for (int k = 0; k < 8; ++k) ov[k] = __float2half_rn(sum[k]);
            *reinterpret_cast<uint4*>(output + (point * 49 + offset) * c + v * 8) = packed;
        }
    }
}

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

// group_norm_relu for a = 1 samples of n = c * b <= 256 values whose groups are 8-value aligned runs of a power of two
// lanes: one warp per sample (each lane one 16-byte vector), the group statistics reduced among the group's lanes.
// The per-(sample, group) warp of group_norm_relu leaves the GPU latency-bound on CMDTop's 16-value groups (Orin,
// 3072 x 128 in 8 groups: 382 us). Same math; the sums run in another order (float32).
extern "C" __global__ void __launch_bounds__(256) group_norm_relu_v8(
        const half* x, const half* gamma, const half* beta, half* y,
        int64_t samples, int groups, int c, int b, float eps) {
    const int64_t sample = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (sample >= samples) return;  // warp-uniform
    const int n = c * b, inner = n / groups, lpg = inner / 8;
    const bool on = lane * 8 < n;
    const int64_t at = sample * n + lane * 8;
    float v[8];
    float sum = 0.f;
    uint4 q = make_uint4(0u, 0u, 0u, 0u);
    if (on) q = *reinterpret_cast<const uint4*>(x + at);
    const __half2* h = reinterpret_cast<const __half2*>(&q);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 f = __half22float2(h[k]);
        v[2 * k] = f.x;
        v[2 * k + 1] = f.y;
        sum += f.x + f.y;
    }
    for (int o = 1; o < lpg; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float mean = sum / inner;
    float sq = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) sq += (v[k] - mean) * (v[k] - mean);
    for (int o = 1; o < lpg; o <<= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    const float rstd = rsqrtf(sq / inner + eps);
    if (!on) return;
    uint4 r;
    __half2* o2 = reinterpret_cast<__half2*>(&r);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float out[2];
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int ch = (lane * 8 + 2 * k + e) / b;
            const float scale = rstd * __half2float(gamma[ch]);
            const float shift = __half2float(beta[ch]) - mean * scale;
            out[e] = fmaxf(v[2 * k + e] * scale + shift, 0.f);
        }
        o2[k] = __floats2half2_rn(out[0], out[1]);
    }
    *reinterpret_cast<uint4*>(y + at) = r;
}

// InstanceNorm2d + ReLU of a channels-last fp16 map [n, h * w, c] (c % 8 == 0, c <= 256), three launches:
// in_partial (per block of pixel rows: per-channel sum and sum of squares, shifted by pixel 0 for stability),
// in_finish (per (sample, channel): scale and shift in float32) and in_apply (y = relu(x * scale + shift), `y` may be `x`).
extern "C" __global__ void __launch_bounds__(256) in_partial(
        const half* x, float* part, int c, int spatial, int rows, int blocks) {
    const int v = c / 8, r = 256 / v;
    const int lane = threadIdx.x % v, ry = threadIdx.x / v;
    const int64_t sample = blockIdx.y;
    const half* xs = x + sample * spatial * c;
    float k[8], s1[8], s2[8];
    {
        const uint4 u = *reinterpret_cast<const uint4*>(xs + lane * 8);
        const half2* h2 = reinterpret_cast<const half2*>(&u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(h2[i]);
            k[2 * i] = f.x; k[2 * i + 1] = f.y;
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) { s1[i] = 0.f; s2[i] = 0.f; }
    const int p0 = blockIdx.x * rows;
    const int p1 = min(p0 + rows, spatial);
    for (int p = p0 + ry; p < p1; p += r) {
        const uint4 u = *reinterpret_cast<const uint4*>(xs + int64_t(p) * c + lane * 8);
        const half2* h2 = reinterpret_cast<const half2*>(&u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(h2[i]);
            const float a = f.x - k[2 * i], b = f.y - k[2 * i + 1];
            s1[2 * i] += a; s2[2 * i] += a * a;
            s1[2 * i + 1] += b; s2[2 * i + 1] += b * b;
        }
    }
    extern __shared__ float sh[];  // [r][c * 2]
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        sh[ry * c * 2 + (lane * 8 + i) * 2] = s1[i];
        sh[ry * c * 2 + (lane * 8 + i) * 2 + 1] = s2[i];
    }
    __syncthreads();
    for (int j = threadIdx.x; j < c * 2; j += 256) {
        float t = 0.f;
        for (int y = 0; y < r; ++y) t += sh[y * c * 2 + j];
        part[(sample * blocks + blockIdx.x) * c * 2 + j] = t;
    }
}

extern "C" __global__ void in_finish(
        const float* part, const half* x, const float* gamma, const float* beta, float* ss,
        int c, int spatial, int blocks, float eps) {
    const int ch = threadIdx.x;
    if (ch >= c) return;
    const int64_t sample = blockIdx.x;
    float a = 0.f, b = 0.f;
    for (int i = 0; i < blocks; ++i) {
        a += part[(sample * blocks + i) * c * 2 + ch * 2];
        b += part[(sample * blocks + i) * c * 2 + ch * 2 + 1];
    }
    const float k = __half2float(x[sample * spatial * c + ch]);
    const float m = a / spatial;
    const float var = fmaxf(b / spatial - m * m, 0.f);
    const float scale = rsqrtf(var + eps) * gamma[ch];
    ss[(sample * c + ch) * 2] = scale;
    ss[(sample * c + ch) * 2 + 1] = beta[ch] - (m + k) * scale;
}

extern "C" __global__ void in_apply(const half* x, const float* ss, half* y, int c, int spatial, int64_t count) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int v = c / 8;
    const int64_t pix = i / v;
    const int ch = (i % v) * 8;
    const int64_t sample = pix / spatial;
    const uint4 u = *reinterpret_cast<const uint4*>(x + i * 8);
    const half2* h2 = reinterpret_cast<const half2*>(&u);
    uint4 o;
    half2* o2 = reinterpret_cast<half2*>(&o);
    const float* s = ss + (sample * c + ch) * 2;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h2[j]);
        o2[j] = __floats2half2_rn(fmaxf(f.x * s[4 * j] + s[4 * j + 1], 0.f), fmaxf(f.y * s[4 * j + 2] + s[4 * j + 3], 0.f));
    }
    *reinterpret_cast<uint4*>(y + i * 8) = o;
}

// The pre-LayerNorm transformer's residual step: h += y (fp16 y widened, the float32 add of `h + y`), then
// layer_norm(h) * gamma + beta rounded to fp16, one warp per row of C (a multiple of 128, at most 1024) values.
// y may be null (no add). Two-pass float32 statistics: the result can differ from torch's Welford kernel by a float32
// ulp before the fp16 rounding.
extern "C" __global__ void __launch_bounds__(256) add_layer_norm_half(
        float* h, const half* y, const float* gamma, const float* beta, half* out, int rows, int c, float eps) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (row >= rows) return;  // warp-uniform
    const int chunks = c / 128;
    float* hr = h + int64_t(row) * c;
    float v[32];
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j < chunks) {
            const int i = (j * 32 + lane) * 4;
            float4 a = *reinterpret_cast<const float4*>(hr + i);
            if (y) {
                const uint2 raw = *reinterpret_cast<const uint2*>(y + int64_t(row) * c + i);
                const __half2* yh = reinterpret_cast<const __half2*>(&raw);
                const float2 y0 = __half22float2(yh[0]), y1 = __half22float2(yh[1]);
                a.x = a.x + y0.x; a.y = a.y + y0.y; a.z = a.z + y1.x; a.w = a.w + y1.y;
                *reinterpret_cast<float4*>(hr + i) = a;
            }
            v[4 * j] = a.x; v[4 * j + 1] = a.y; v[4 * j + 2] = a.z; v[4 * j + 3] = a.w;
            sum += (a.x + a.y) + (a.z + a.w);
        }
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float mean = sum / c;
    float sq = 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j < chunks) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) sq += (v[4 * j + e] - mean) * (v[4 * j + e] - mean);
        }
    }
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    const float rstd = rsqrtf(sq / c + eps);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j < chunks) {
            const int i = (j * 32 + lane) * 4;
            const float4 g = *reinterpret_cast<const float4*>(gamma + i);
            const float4 b = *reinterpret_cast<const float4*>(beta + i);
            uint2 r;
            __half2* o2 = reinterpret_cast<__half2*>(&r);
            o2[0] = __floats2half2_rn((v[4 * j] - mean) * rstd * g.x + b.x, (v[4 * j + 1] - mean) * rstd * g.y + b.y);
            o2[1] = __floats2half2_rn((v[4 * j + 2] - mean) * rstd * g.z + b.z,
                                      (v[4 * j + 3] - mean) * rstd * g.w + b.w);
            *reinterpret_cast<uint2*>(out + int64_t(row) * c + i) = r;
        }
    }
}

__device__ inline float gelu_tanh(float v) {
    float t;  // to 2^-11, as the fp16 rounding of a GELU of its own
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(v * (.7978845608f + .0356774081f * v * v)));
    return .5f * v * (1.f + t);
}

// TAPIR's temporal mixing: y = x + for every channel the sum of 4 chains conv(gelu(conv(z))), 3 taps along T each, zero
// padding. x, z, y: [N, T, C], C a multiple of 4. w: [29, C]: per chain the taps, bias and second taps; the second biases'
// sum. A thread runs 4 channels of one track down T, its sums in float32.
extern "C" __global__ void __launch_bounds__(256) temporal_mix(const uint2* x, const uint2* z, const uint2* w, uint2* y,
                                                               int64_t count, int t, int c) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int v = c / 4, lane = i % v;
    const int64_t first = i / v * t * v + lane;
    auto load = [](const uint2* p, float* f) {
        const uint2 raw = *p;
        const __half2* h = reinterpret_cast<const __half2*>(&raw);
        const float2 a = __half22float2(h[0]), b = __half22float2(h[1]);
        f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y;
    };
    float taps[29][4];
    #pragma unroll
    for (int k = 0; k < 29; ++k) load(w + k * v + lane, taps[k]);
    float before[4] = {}, now[4], next[4], sum[3][4] = {};  // rows j - 1, j, j + 1 of z; the sums of the same rows
    load(z + first, now);
    for (int j = 0; j < t; ++j) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) next[e] = 0.f;
        if (j + 1 < t) load(z + first + int64_t(j + 1) * v, next);
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            #pragma unroll
            for (int m = 0; m < 28; m += 7) {
                const float h = gelu_tanh(before[e] * taps[m][e] + now[e] * taps[m + 1][e] + next[e] * taps[m + 2][e] + taps[m + 3][e]);
                sum[0][e] += h * taps[m + 6][e];
                sum[1][e] += h * taps[m + 5][e];
                sum[2][e] += h * taps[m + 4][e];
            }
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {  // row j - 1 is complete, and the last one behind it
            if (r == 0 ? j > 0 : j + 1 == t) {
                const int64_t at = first + int64_t(j - 1 + r) * v;
                float old[4];
                load(x + at, old);
                #pragma unroll
                for (int e = 0; e < 4; ++e) old[e] += sum[r][e] + taps[28][e];
                uint2 out;
                __half2* o = reinterpret_cast<__half2*>(&out);
                o[0] = __floats2half2_rn(old[0], old[1]); o[1] = __floats2half2_rn(old[2], old[3]);
                y[at] = out;
            }
        }
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            before[e] = now[e]; now[e] = next[e];
            sum[0][e] = sum[1][e]; sum[1][e] = sum[2][e]; sum[2][e] = 0.f;
        }
    }
}

// AllTracker's correlation lookup: the 9 x 9 bilinear samples of each centre's own [h, w] map, edges clamped, x offset
// first. All share the centre's fraction: 10 x 10 cells. A thread writes the 9 y offsets of one x offset.
extern "C" __global__ void __launch_bounds__(252) windows(const half* maps, const float2* centres, half* out,
                                                          int64_t count, int h, int w, int stride, float scale) {
    const int64_t p = int64_t(blockIdx.x) * blockDim.y + threadIdx.y;
    if (p >= count) return;
    const float x = fminf(fmaxf(centres[p].x * scale, -8.f), w + 8.f), y = fminf(fmaxf(centres[p].y * scale, -8.f), h + 8.f);
    const int ix = __float2int_rd(x), iy = __float2int_rd(y), a = threadIdx.x;
    const float fx = x - ix, fy = y - iy;
    const half* map = maps + p * h * w;
    const int x0 = min(max(ix + a - 4, 0), w - 1), x1 = min(max(ix + a - 3, 0), w - 1);
    float above = 0.f;
    #pragma unroll
    for (int j = 0; j < 10; ++j) {
        const half* row = map + min(max(iy + j - 4, 0), h - 1) * w;
        const float left = row[x0], value = left + (float(row[x1]) - left) * fx;
        if (j) out[p * stride + a * 9 + j - 1] = __float2half_rn(above + (value - above) * fy);
        above = value;
    }
}

// Bilinear samples of each [h, w] map at its own points: grid_sample (align_corners=False, zeros outside) with float32
// coordinates on an fp16 map. A thread per sample.
extern "C" __global__ void __launch_bounds__(256) map_points(const half* maps, const float2* grid, half* out, int64_t count,
                                                             int points, int h, int w) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float x = ((grid[i].x + 1.f) * w - 1.f) * .5f, y = ((grid[i].y + 1.f) * h - 1.f) * .5f;
    float sum = 0.f;
    if (x > -1.f && x < w && y > -1.f && y < h) {
        const int ix = __float2int_rd(x), iy = __float2int_rd(y);
        const float fx = x - ix, fy = y - iy;
        const half* map = maps + i / points * h * w;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int cx = ix + k % 2, cy = iy + k / 2;
            if (unsigned(cx) < unsigned(w) && unsigned(cy) < unsigned(h))
                sum += float(map[cy * w + cx]) * (k % 2 ? fx : 1.f - fx) * (k / 2 ? fy : 1.f - fy);
        }
    }
    out[i] = __float2half_rn(sum);
}
