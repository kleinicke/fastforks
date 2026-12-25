// Instance norm (affine) + LeakyReLU of channels-last 3D fp16 activations, in place: nnU-Net's conv block epilogue.
//
// x: [N, S, C] fp16 (channels_last_3d, S = D * H * W), C % 8 == 0, 16-byte aligned. Three launches:
//   in_stats_h: per (n, c) shifted sums  sum(x - k), sum((x - k)^2)  in fp32 (k = x[n, 0, c], against cancellation),
//               each block writes its own shifted moments into [N, blocks, C, 2].
//   in_final_h: scale = w * rsqrt(var + eps), shift = b - mean * scale  (biased variance, as InstanceNorm3d) into
//               stats, in place.
//   in_apply_h: y = x * scale + shift (fp32), y = y >= 0 ? y : slope * y, stored fp16; 8 channels per thread.
#include <cuda_fp16.h>
#include <cmath>
#include <stdint.h>

union H8 {
    uint4 u;
    __half2 h[4];
};

static __device__ __forceinline__ __half2 residual_act(__half2 x, __half2 skip, float slope) {
    // The original residual add stores half before LeakyReLU promotes to float.
    const auto sum = __half22float2(__hadd2_rn(x, skip));
    return __floats2half2_rn(sum.x > 0.f ? sum.x : sum.x * slope, sum.y > 0.f ? sum.y : sum.y * slope);
}

template <bool Packed, typename Index>
__device__ __forceinline__ void accumulate_h(__half* out, const __half* logits, const __half* gaussian,
                                             int channels, int d, int h, int w, int64_t oz, int64_t oy, int64_t ox) {
    const int units = Packed ? channels / 2 : channels;
    const Index count = (Index)d * h * w * units;
    for (Index i = (Index)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (Index)gridDim.x * blockDim.x) {
        const Index r = i / units, c = i % units;
        const Index row = r / w;
        const int64_t offset = (row / h) * oz + (row % h) * oy + (r % w) * ox;
        const __half g = gaussian[r];
        if constexpr (Packed) {
            auto* a = reinterpret_cast<__half2*>(out + offset);
            const __half2 x = reinterpret_cast<const __half2*>(logits)[i];
            a[c] = __hadd2_rn(a[c], __hmul2_rn(x, __halves2half2(g, g)));
        } else {
            out[offset + c] = __hadd_rn(out[offset + c], __hmul_rn(logits[i], g));
        }
    }
}

extern "C" __global__ void vol_accum_h(__half* __restrict__ out, const __half* __restrict__ logits,
                                       const __half* __restrict__ gaussian, int channels, int d,
                                       int h, int w, int64_t oz, int64_t oy, int64_t ox, int packed) {
    const bool narrow = (int64_t)d * h * w * (packed ? channels / 2 : channels) <= INT32_MAX;
    if (packed && narrow) {
        accumulate_h<true, uint32_t>(out, logits, gaussian, channels, d, h, w, oz, oy, ox);
    } else if (packed) {
        accumulate_h<true, int64_t>(out, logits, gaussian, channels, d, h, w, oz, oy, ox);
    } else if (narrow) {
        accumulate_h<false, uint32_t>(out, logits, gaussian, channels, d, h, w, oz, oy, ox);
    } else {
        accumulate_h<false, int64_t>(out, logits, gaussian, channels, d, h, w, oz, oy, ox);
    }
}

// The 1x1x1 segmentation head of a window, weighted and added to the volume's scores: out += (features * weight + bias) * gaussian.
// A block takes 128 voxels of a line and 32, 64 or 128 classes. features [D, H, W, C] fp16 (C % 8 == 0) and weight [classes, C], 16-byte
// aligned; out [D, H, W, classes] in a larger volume, consecutive along W.
struct EpiArgs {
    __half* out;  // a line
    const __half* gaussian;
};
#include "fused_conv.h"

DEVICE void store(EpiArgs const& a, long long p, int n, int N, float (&v)[8]) {
    const float g = __half2float(a.gaussian[p]);
    __half* const to = a.out + p * N + n;
    const bool pairs = !(N % 2 || (uintptr_t)to % 4);
    __half2 old[4];  // all loads before the first store: they do not wait for each other
#pragma unroll
    for (int k = 0; k < 8; k += 2)
        if (n + k < N) old[k / 2] = pairs ? *reinterpret_cast<__half2*>(to + k) : __halves2half2(to[k], to[k + (n + k + 1 < N)]);
#pragma unroll
    for (int k = 0; k < 8; k += 2) {
        const float2 o = __half22float2(old[k / 2]);
        const __half2 sum = __floats2half2_rn(fmaf(v[k], g, o.x), fmaf(v[k + 1], g, o.y));
        if (n + k >= N) continue;
        if (pairs) *reinterpret_cast<__half2*>(to + k) = sum;
        else {
            to[k] = sum.x;
            if (n + k + 1 < N) to[k + 1] = sum.y;
        }
    }
}

template <class F>
DEVICE void head_accumulate(__half* out, const __half* features, const __half* weight, const __half* bias, const __half* gaussian,
                            int channels, int classes, int h, int w, int64_t oz, int64_t oy) {
    extern __shared__ __align__(128) char smem[];
    const int64_t line = ((int64_t)blockIdx.z * h + blockIdx.y) * w;
    const int across = (classes + F::TN - 1) / F::TN, n = blockIdx.x % across * F::TN, m = blockIdx.x / across * F::TM;
    constexpr int one = 1 << 30;  // image: a line of voxels, those behind its end are padding
    const Conv p{features + line * channels, weight, 1, 1, w, channels, classes, 1, 1, 0, 0, 1, 1, 1, w, channels, bias};
    const typename F::Params P{p, {out + blockIdx.z * oz + blockIdx.y * oy, gaussian + line}, one, one, one, true, false};
    float acc[4 * F::Frags];
    Columns k;
    F::run(P, m, n, (unsigned)__cvta_generic_to_shared(smem), threadIdx.x / 32, acc, k);
    F::finish(p, P.e, w, classes, m, n, reinterpret_cast<float*>(smem), threadIdx.x / 32, acc, k);
}
#define HEAD(TN, WN, THREADS, BLOCKS)                                                                                        \
    extern "C" __global__ void __launch_bounds__(THREADS, BLOCKS) vol_head_accum##TN##_h(                                    \
        __half* __restrict__ out, const __half* __restrict__ features, const __half* __restrict__ weight,                    \
        const __half* __restrict__ bias, const __half* __restrict__ gaussian, int channels, int classes, int h, int w,       \
        int64_t oz, int64_t oy) {                                                                                            \
        using Tile = Fused<Fp32, false, 128, TN, WN, 3>;                                                                     \
        static_assert(Tile::Threads == THREADS && Tile::PerSM == BLOCKS, "launch bounds");                                   \
        head_accumulate<Tile>(out, features, weight, bias, gaussian, channels, classes, h, w, oz, oy);                       \
    }
HEAD(32, 32, 128, 4)
HEAD(64, 32, 256, 2)
HEAD(128, 64, 256, 2)
#undef HEAD

// The same half-pixel coordinates and order of operations as PyTorch's CUDA trilinear upsampling.
struct SamplingAxis {
    int base, next;
    float w0, w1;
};

static __device__ __forceinline__ SamplingAxis resample_axis(int out, int size, float scale) {
    const float pos = fmaxf(fmaf(scale, out + 0.5f, -0.5f), 0.0f);
    const int lo = (int)pos;
    const float weight = pos - lo;
    return {lo, lo + (lo < size - 1), 1.f - weight, weight};
}

// Labels of scores resampled as PyTorch's CUDA trilinear upsampling does it (along x, then y, then z), for a slab of source
// planes `first_src`, ... and the output planes `first_out`, ... that end in it. `previous`: the plane before `first_src`, packed.
// A block takes `high` x `wide` outputs of a plane through all output planes, `lanes` threads each. A thread has `OWN` channels:
// per source plane it interpolates them along x for one source row (`shared`: a row serves several outputs) into shared memory,
// then along y, and keeps the last two planes for the outputs between them. `Packed`: scores in aligned pairs. `norm` or null: the
// scores are to be divided by these weights [D, H, W] of a wider volume, those before `first_src` by `previous_norm`, packed.
// `bias` [channels] or null: added afterwards (here to both planes between which z interpolates, their weights sum to 1).
constexpr int OWN = 16;
constexpr int PAGE = 640;  // values of a channel index in shared memory: [source row][x][lane]

template <bool Packed>
__device__ __forceinline__ void resize_labels(
    uint8_t* __restrict__ out, const __half* __restrict__ current, const __half* __restrict__ previous,
    const __half* __restrict__ norm, const __half* __restrict__ previous_norm, const float* __restrict__ bias, int channels,
    int src_d, int src_h, int src_w, int first_src, int out_h, int out_w, int out_depth, int first_out, int high, int wide,
    int lanes, int shared, int64_t zs, int64_t ys, int64_t xs, int64_t norm_zs, int64_t norm_ys, float zscale, float yscale,
    float xscale) {
    extern __shared__ __align__(128) char smem[];
    const int across = (out_w + wide - 1) / wide, y0 = blockIdx.x / across * high, x0 = blockIdx.x % across * wide;
    const int lane = threadIdx.x % lanes, iy = threadIdx.x / lanes / wide, ix = threadIdx.x / lanes % wide;
    const auto x = resample_axis(min(x0 + ix, out_w - 1), src_w, xscale);
    const auto row = [&](int i) { return resample_axis(min(y0 + i, out_h - 1), src_h, yscale); };
    const int top = row(0).base, rows = shared ? row(high - 1).next - top + 1 : 2 * high;
    const auto y = row(iy);
    const int line = wide * lanes;
    float* const mine = reinterpret_cast<float*>(smem) + ix * lanes + lane;
    const float* const upper = mine + (shared ? y.base - top : 2 * iy) * line;
    const float* const lower = shared ? upper + (y.next - y.base) * line : upper + line;
    int own = 0;  // channels: pairs `lane`, `lane + lanes`, ...
#pragma unroll
    for (int j = 0; j < OWN; ++j) own += (lane + j / 2 * lanes) * 2 + j % 2 < channels;
    for (int j = own; j < OWN; ++j)  // the others: NaN, never larger
        for (int r = iy; r < rows; r += high) mine[j * PAGE + r * line] = NAN;
    float before[OWN], now[OWN];
#pragma unroll
    for (int j = 0; j < OWN; ++j) now[j] = 0.f;
    for (int i = 0, k = -1; i < out_depth;) {
        const auto z = resample_axis(first_out + i, src_d, zscale);
        if (k != z.base + 1) {  // the next source plane; behind the last one: that one again
            k = k < z.base ? z.base : k + 1;
            const int plane = min(k, src_d - 1);
            const bool old = plane < first_src;
            const int64_t dy = old ? (int64_t)src_w * channels : ys, dx = old ? channels : xs;
            const __half* from = (old ? previous : current + (plane - first_src) * zs) + x.base * dx + lane * 2;
            const int64_t right = (x.next - x.base) * dx;
            const __half* by = old ? previous_norm : norm + (plane - first_src) * norm_zs;
            __syncthreads();
            for (int r = iy; r < rows; r += high) {
                const int line_in = shared ? top + r : r % 2 ? row(r / 2).next : row(r / 2).base;
                const __half *a = from + line_in * dy, *b = by + line_in * (old ? src_w : norm_ys);
                const float w0 = norm ? x.w0 / __half2float(b[x.base]) : x.w0, w1 = norm ? x.w1 / __half2float(b[x.next]) : x.w1;
                __half2 u[OWN / 2], v[OWN / 2];
#pragma unroll
                for (int j = 0; j < OWN / 2; ++j) {  // no branches: loads wait for each other across them
                    const __half* p = a + (2 * j < own ? j * lanes * 2 : 0);
                    const auto pair = [&](const __half* p) {
                        return Packed ? *reinterpret_cast<const __half2*>(p) : __halves2half2(p[0], p[2 * j + 1 < own]);
                    };
                    u[j] = pair(p), v[j] = pair(p + right);
                }
#pragma unroll
                for (int j = 0; j < OWN / 2; ++j) {
                    const float2 p = __half22float2(u[j]), q = __half22float2(v[j]);
                    float* to = mine + 2 * j * PAGE + r * line;
                    if (2 * j < own) to[0] = w0 * p.x + w1 * q.x;
                    if (2 * j + 1 < own) to[PAGE] = w0 * p.y + w1 * q.y;
                }
            }
            __syncthreads();
#pragma unroll
            for (int j = 0; j < OWN; ++j) {
                before[j] = now[j];
                now[j] = y.w0 * upper[j * PAGE] + y.w1 * lower[j * PAGE];
                if (bias && j < own) now[j] += bias[(lane + j / 2 * lanes) * 2 + j % 2];
            }
            continue;
        }
        float best = -INFINITY;
        int index = 0;
#pragma unroll
        for (int j = 0; j < OWN; ++j) {
            const float v = z.w0 * before[j] + z.w1 * now[j];
            if (v > best) best = v, index = j;
        }
        index = (lane + index / 2 * lanes) * 2 + index % 2;
        for (int d = lanes / 2; d; d /= 2) {  // the first of equal scores
            const float v = __shfl_xor_sync(~0u, best, d);
            const int c = __shfl_xor_sync(~0u, index, d);
            if (v > best || (v == best && c < index)) best = v, index = c;
        }
        if (!lane && y0 + iy < out_h && x0 + ix < out_w)
            out[((int64_t)i * out_h + y0 + iy) * out_w + x0 + ix] = (uint8_t)index;
        ++i;
    }
}

#define RESIZE(HALVES)                                                                                                       \
    extern "C" __global__ void __launch_bounds__(512, 2) vol_resize_labels##HALVES##_h(                                      \
        uint8_t* __restrict__ out, const __half* __restrict__ current, const __half* __restrict__ previous,                  \
        const __half* __restrict__ norm, const __half* __restrict__ previous_norm, const float* __restrict__ bias,           \
        int channels, int src_d, int src_h, int src_w, int first_src, int out_h, int out_w, int out_depth, int first_out,    \
        int high, int wide, int lanes, int shared, int64_t zs, int64_t ys, int64_t xs, int64_t norm_zs, int64_t norm_ys,     \
        float zscale, float yscale, float xscale) {                                                                          \
        resize_labels<HALVES == 2>(out, current, previous, norm, previous_norm, bias, channels, src_d, src_h, src_w,         \
                                   first_src, out_h, out_w, out_depth, first_out, high, wide, lanes, shared, zs, ys, xs,     \
                                   norm_zs, norm_ys, zscale, yscale, xscale);                                                \
    }
RESIZE(1)
RESIZE(2)
#undef RESIZE

// grid (blocks, N), block (C / 8, rows); shared rows * C * 2 floats
extern "C" __global__ void in_stats_h(const __half* __restrict__ x, float* __restrict__ stats, int S, int C, const __half* conv_bias) {
    extern __shared__ float sh[];
    const int c8 = threadIdx.x, C8 = blockDim.x, n = blockIdx.y;
    const __half* xn = x + (int64_t)n * S * C;
    H8 k;
    k.u = *reinterpret_cast<const uint4*>(xn + c8 * 8);
    H8 bias;
    if (conv_bias) bias.u = __ldg(reinterpret_cast<const uint4*>(conv_bias) + c8);
    float kf[8], s1[8], s2[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(conv_bias ? __hadd2(k.h[j], bias.h[j]) : k.h[j]);
        kf[2 * j] = f.x;
        kf[2 * j + 1] = f.y;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) s1[j] = s2[j] = 0.f;
    for (int64_t r = (int64_t)blockIdx.x * blockDim.y + threadIdx.y; r < S; r += (int64_t)gridDim.x * blockDim.y) {
        H8 v;
        v.u = __ldg(reinterpret_cast<const uint4*>(xn + r * C + c8 * 8));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(conv_bias ? __hadd2(v.h[j], bias.h[j]) : v.h[j]);
            float a = f.x - kf[2 * j], b = f.y - kf[2 * j + 1];
            s1[2 * j] += a;
            s2[2 * j] = fmaf(a, a, s2[2 * j]);
            s1[2 * j + 1] += b;
            s2[2 * j + 1] = fmaf(b, b, s2[2 * j + 1]);
        }
    }
    float* row = sh + (threadIdx.y * C8 + c8) * 16;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        row[j] = s1[j];
        row[8 + j] = s2[j];
    }
    __syncthreads();
    // threads of the block sum one (channel, moment) column each over the rows
    const int t = threadIdx.y * C8 + c8, nt = C8 * blockDim.y;
    for (int q = t; q < C * 2; q += nt) {
        int c = q >> 1, m = q & 1;  // channel c = c8' * 8 + j
        int cc8 = c >> 3, j = c & 7;
        float acc = 0.f;
        for (int y = 0; y < blockDim.y; ++y) acc += sh[(y * C8 + cc8) * 16 + m * 8 + j];
        stats[(((int64_t)n * gridDim.x + blockIdx.x) * C + c) * 2 + m] = acc;
    }
}

// Reduce the block moments in a fixed order. Adjacent lanes read adjacent
// channels and eight cooperating warps cover the spatial block axis.
extern "C" __global__ void in_final_h(const __half* __restrict__ x, const float2* __restrict__ partial,
                                      float2* __restrict__ stats, const __half* __restrict__ w,
                                      const __half* __restrict__ b, int blocks, int S, int C, float eps, const __half* conv_bias) {
    __shared__ float2 sums[8][32];
    int n = blockIdx.y, c = blockIdx.x * 32 + threadIdx.x;
    float2 sum = make_float2(0.f, 0.f);
    if (c < C) {
        for (int i = threadIdx.y; i < blocks; i += 8) {
            float2 v = partial[((int64_t)n * blocks + i) * C + c];
            sum.x += v.x;
            sum.y += v.y;
        }
    }
    sums[threadIdx.y][threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.y || c >= C) return;
    #pragma unroll
    for (int i = 1; i < 8; ++i) {
        sum.x += sums[i][threadIdx.x].x;
        sum.y += sums[i][threadIdx.x].y;
    }
    __half first = x[(int64_t)n * S * C + c];
    float k = __half2float(conv_bias ? __hadd(first, conv_bias[c]) : first);
    float inv = 1.f / (float)S;
    float d = sum.x * inv;
    float var = fmaxf(fmaf(-d, d, sum.y * inv), 0.f);
    float scale = __half2float(w[c]) * rsqrtf(var + eps);
    stats[(int64_t)n*C+c] = make_float2(scale, fmaf(-(k + d), scale, __half2float(b[c])));
}

// N * S * C / 8 grid-stride items
template <bool Residual>
static __device__ __forceinline__ void in_apply(__half* __restrict__ x, const float* __restrict__ stats, int64_t total,
                                                int S, int C, float slope, const __half* conv_bias,
                                                const uint4* __restrict__ skip, float residual_slope) {
    const int C8 = C >> 3;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (int64_t)gridDim.x * blockDim.x) {
        int c8 = (int)(i % C8);
        int n = (int)(i / ((int64_t)S * C8));
        const float4* st = reinterpret_cast<const float4*>(stats + ((int64_t)n * C + c8 * 8) * 2);
        H8 bias;
        if (conv_bias) bias.u = __ldg(reinterpret_cast<const uint4*>(conv_bias) + c8);
        H8 v, r;
        v.u = reinterpret_cast<uint4*>(x)[i];
        if constexpr (Residual) r.u = skip[i];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float4 p = __ldg(st + j);  // scale, shift of channels 2j, 2j+1
            float2 f = __half22float2(conv_bias ? __hadd2(v.h[j], bias.h[j]) : v.h[j]);
            float a = fmaf(f.x, p.x, p.y), bb = fmaf(f.y, p.z, p.w);
            a = a >= 0.f ? a : a * slope;
            bb = bb >= 0.f ? bb : bb * slope;
            v.h[j] = __floats2half2_rn(a, bb);
            if constexpr (Residual) v.h[j] = residual_act(v.h[j], r.h[j], residual_slope);
        }
        reinterpret_cast<uint4*>(x)[i] = v.u;
    }
}

extern "C" __global__ void in_apply_h(__half* __restrict__ x, const float* __restrict__ stats, int64_t total, int S,
                                      int C, float slope, const __half* conv_bias) {
    in_apply<false>(x, stats, total, S, C, slope, conv_bias, nullptr, 0.f);
}

extern "C" __global__ void in_apply_residual_h(__half* __restrict__ x, const float* __restrict__ stats, int64_t total,
                                               int S, int C, float slope, const __half* conv_bias,
                                               const uint4* __restrict__ skip, float residual_slope) {
    in_apply<true>(x, stats, total, S, C, slope, conv_bias, skip, residual_slope);
}

extern "C" __global__ void vol_gaussian_h(const double* __restrict__ axes, __half* __restrict__ out,
                                         int* __restrict__ smallest, int d, int h, int w, int64_t count) {
    // Match the CPU outer product and its FP64 -> FP32 -> FP16 rounding.
    const double scale = axes[d + h + w];
    int best = 0x7c00;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (int64_t)gridDim.x * blockDim.x) {
        const int64_t row = i / w;
        const double a = axes[row / h], b = axes[d + row % h], c = axes[d + h + i % w];
        const auto val = __float2half_rn(__double2float_rn(__ddiv_rn(__dmul_rn(__dmul_rn(a, b), c), scale)));
        out[i] = val;
        const unsigned bits = __half_as_ushort(val);
        if (bits) best = min(best, (int)bits);
    }
    // The launcher uses 256 threads. Positive FP16 values sort by their unsigned bits.
    __shared__ int mins[8];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int step = 16; step; step /= 2) {
        best = min(best, __shfl_down_sync(0xffffffff, best, step));
    }
    if (!lane) mins[warp] = best;
    __syncthreads();
    if (!warp) {
        best = lane < blockDim.x / 32 ? mins[lane] : 0x7c00;
        for (int step = 16; step; step /= 2) {
            best = min(best, __shfl_down_sync(0xffffffff, best, step));
        }
        if (!lane) atomicMin(smallest, best);
    }
}

extern "C" __global__ void vol_gaussian_fix_h(__half* __restrict__ out, const int* __restrict__ smallest, int64_t count) {
    const auto fallback = __ushort_as_half((unsigned short)*smallest);
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (int64_t)gridDim.x * blockDim.x) {
        if (!__half_as_ushort(out[i])) out[i] = fallback;
    }
}

template <typename T>
__device__ __forceinline__ T norm_cast(float v) { return T(v); }
template <>
__device__ __forceinline__ __half norm_cast<__half>(float v) { return __float2half_rn(v); }

template <typename T>
__device__ void normalize_ct(const float* __restrict__ src, T* __restrict__ dst,
        int h, int w, int64_t count, int64_t sd, int64_t sh, int64_t sw,
        int64_t od, int64_t oh, int64_t ow, float lower, float upper, float mean, float invstd) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += int64_t(gridDim.x) * blockDim.x) {
        const int64_t row = i / w, x = i % w, y = row % h, z = row / h;
        const float v = src[z * sd + y * sh + x * sw];
        const float clipped = isnan(v) ? v : fminf(fmaxf(v, lower), upper);
        dst[z * od + y * oh + x * ow] = norm_cast<T>(__fmul_rn(__fsub_rn(clipped, mean), invstd));
    }
}

extern "C" __global__ void vol_ct_norm_f(const float* src, float* dst, int h, int w, int64_t count,
        int64_t sd, int64_t sh, int64_t sw, int64_t od, int64_t oh, int64_t ow,
        float lower, float upper, float mean, float invstd) {
    normalize_ct(src, dst, h, w, count, sd, sh, sw, od, oh, ow, lower, upper, mean, invstd);
}

extern "C" __global__ void vol_ct_norm_h(const float* src, __half* dst, int h, int w, int64_t count,
        int64_t sd, int64_t sh, int64_t sw, int64_t od, int64_t oh, int64_t ow,
        float lower, float upper, float mean, float invstd) {
    normalize_ct(src, dst, h, w, count, sd, sh, sw, od, oh, ow, lower, upper, mean, invstd);
}

extern "C" __global__ void vol_merge_u8(const uint8_t* __restrict__ src, const uint8_t* __restrict__ lut,
        uint8_t* __restrict__ out, int h, int w, int write_zero, int lut_size, int64_t count,
        int64_t sd, int64_t sh, int64_t sw, int64_t od, int64_t oh, int64_t ow) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += int64_t(gridDim.x) * blockDim.x) {
        const int64_t row = i / w, x = i % w, y = row % h, z = row / h;
        const uint8_t label = src[z * sd + y * sh + x * sw];
        const uint8_t mapped = lut ? (label < lut_size ? lut[label] : 0) : label;
        if (write_zero || mapped)
            out[z * od + y * oh + x * ow] = mapped;
    }
}

__device__ __forceinline__ __half2 vol_rotary_pair_h(__half2 value, float2 sin, float2 cos) {
    const float2 x = __half22float2(value);
    // Eager rounds both FP32 products before adding, then rounds once to FP16.
    const float even = __fadd_rn(__fmul_rn(x.x, cos.x), __fmul_rn(-x.y, sin.x));
    const float odd = __fadd_rn(__fmul_rn(x.y, cos.y), __fmul_rn(x.x, sin.y));
    return __floats2half2_rn(even, odd);
}

extern "C" __global__ void vol_rotary_padded66_h(const __half2* __restrict__ x, const float2* __restrict__ sin,
        const float2* __restrict__ cos, __half2* __restrict__ out, int tokens, int heads,
        int64_t batch_stride, int64_t head_stride, int64_t token_stride) {
    constexpr int lanes = 32;
    constexpr int pairs = 33, padded_pairs = 36;
    const int lane = threadIdx.x % lanes;
    const unsigned token = blockIdx.x * (blockDim.x / lanes) + threadIdx.x / lanes;
    if (token >= static_cast<unsigned>(tokens))
        return;
    const unsigned head = blockIdx.y, batch = blockIdx.z;
    const int64_t row = (int64_t(batch) * heads + head) * tokens + token;
    const auto* src = x + batch * batch_stride + head * head_stride + token * token_stride;
    const auto* angles_s = sin + int64_t(token) * pairs;
    const auto* angles_c = cos + int64_t(token) * pairs;
    auto* dst = out + row * padded_pairs;
    dst[lane] = vol_rotary_pair_h(src[lane], angles_s[lane], angles_c[lane]);
    if (lane < padded_pairs - lanes) {
        dst[lane + lanes] = lane == 0
            ? vol_rotary_pair_h(src[lanes], angles_s[lanes], angles_c[lanes])
            : __float2half2_rn(0.f);
    }
}

// ViT pre-norm block step on the float32 residual stream: x += gamma * branch (fp16 branch / gamma, one fp32 fma as
// PyTorch's addcmul_), then y = layer_norm(x) * w + b stored fp16 (fp32 statistics, two passes over registers).
// x: [rows, C] fp32, C % 4 == 0, C <= 4 * 32 * 16 (`per_lane`); one warp per row; branch may be null (norm only).
// y may alias branch: each thread stores y only at the vectors it has already read from branch.
extern "C" __global__ void vol_residual_ln_h(float4* __restrict__ x, const uint2* branch,
        const uint2* __restrict__ gamma, const uint2* __restrict__ weight, const uint2* __restrict__ bias,
        uint2* y, int channels, int64_t rows, float eps) {
    constexpr int lanes = 32, per_lane = 16;
    const int lane = threadIdx.x % lanes;
    const int64_t row = int64_t(blockIdx.x) * (blockDim.x / lanes) + threadIdx.x / lanes;
    if (row >= rows)
        return;
    const int vectors = channels / 4;
    float4* xr = x + row * vectors;
    float4 v[per_lane];
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < per_lane; ++k) {
        const int i = lane + k * lanes;
        if (i < vectors) {
            v[k] = xr[i];
            if (branch) {
                const uint2 bu = branch[row * vectors + i], gu = gamma[i];
                const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&bu.x));
                const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&bu.y));
                const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&gu.x));
                const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&gu.y));
                v[k].x = __fmaf_rn(g0.x, b0.x, v[k].x);
                v[k].y = __fmaf_rn(g0.y, b0.y, v[k].y);
                v[k].z = __fmaf_rn(g1.x, b1.x, v[k].z);
                v[k].w = __fmaf_rn(g1.y, b1.y, v[k].w);
                xr[i] = v[k];
            }
            sum += (v[k].x + v[k].y) + (v[k].z + v[k].w);
        }
    }
#pragma unroll
    for (int o = lanes / 2; o; o /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float mean = sum / channels;
    float sq = 0.f;
#pragma unroll
    for (int k = 0; k < per_lane; ++k) {
        if (lane + k * lanes < vectors) {
            const float a = v[k].x - mean, b = v[k].y - mean, c = v[k].z - mean, d = v[k].w - mean;
            sq += (a * a + b * b) + (c * c + d * d);
        }
    }
#pragma unroll
    for (int o = lanes / 2; o; o /= 2) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    const float rstd = rsqrtf(sq / channels + eps);
#pragma unroll
    for (int k = 0; k < per_lane; ++k) {
        const int i = lane + k * lanes;
        if (i < vectors) {
            const uint2 wu = weight[i], bu = bias[i];
            const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&wu.x));
            const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&wu.y));
            const float2 c0 = __half22float2(*reinterpret_cast<const __half2*>(&bu.x));
            const float2 c1 = __half22float2(*reinterpret_cast<const __half2*>(&bu.y));
            const __half2 h0 = __floats2half2_rn((v[k].x - mean) * rstd * w0.x + c0.x, (v[k].y - mean) * rstd * w0.y + c0.y);
            const __half2 h1 = __floats2half2_rn((v[k].z - mean) * rstd * w1.x + c1.x, (v[k].w - mean) * rstd * w1.y + c1.y);
            uint2 out;
            out.x = *reinterpret_cast<const unsigned*>(&h0);
            out.y = *reinterpret_cast<const unsigned*>(&h1);
            y[row * vectors + i] = out;
        }
    }
}
