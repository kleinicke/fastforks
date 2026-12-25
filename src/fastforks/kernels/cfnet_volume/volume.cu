#include <cuda_fp16.h>
#include <stdint.h>

union Half8 {
    uint4 u;
    __half h[8];
};

__device__ __forceinline__ Half8 load8(const half* p, bool ok) {
    Half8 v;
    v.u = ok ? __ldg(reinterpret_cast<const uint4*>(p)) : make_uint4(0, 0, 0, 0);
    return v;
}

__device__ __forceinline__ Half8 load_group(const half* p, int width) {  // 8 channels, or 4 and zeros
    if (width == 8) return load8(p, true);
    const uint2 lo = __ldg(reinterpret_cast<const uint2*>(p));
    Half8 v;
    v.u = make_uint4(lo.x, lo.y, 0, 0);
    return v;
}

// Whole shifts (uniform disparities, or the whole part of CFNet's samples), correlation in groups of `width` (4 or 8)
// channels. Dense channels-last features and volume: correlation | left | right | (refinement) sample | zeros up to
// `channels`.
template <typename Out, bool Refinement>
__device__ void volume(const half* gl, const half* gr, const half* cl, const half* cr, const float* samples, Out* out,
        int groups, int width, int cc, int channels, int d, int h, int w, int64_t total) {
    const int64_t hw = int64_t(h) * w;
    for (int64_t t = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; t < total; t += int64_t(gridDim.x) * blockDim.x) {
        const int64_t row = t / channels, b = row / hw, pixel = row - b * hw;  // row: of the features
        const int ch = int(t - row * channels), x = int(pixel % w);
        const int kind = ch < groups ? 0 : ch < groups + cc ? 1 : ch < groups + 2 * cc ? 2 : 3;
        const half* const right = kind ? cr + (ch - groups - cc) : gr + ch * width;
        const float own = kind == 1 ? __half2float(cl[row * cc + ch - groups]) : 0.f;
        const Half8 left = kind ? Half8{} : load_group(gl + (row * groups + ch) * width, width);
        Out* o = out + (b * d * hw + pixel) * channels + ch;
        for (int z = 0; z < d; ++z, o += hw * channels) {
            const float shift = Refinement ? samples[(b * d + z) * hw + pixel] : float(z);
            const float xr = float(x) - shift;
            const bool valid = xr >= 0.f && xr <= w - 1;
            float value = 0.f;
            if (kind == 1) {
                value = Refinement || valid ? own : 0.f;
            } else if (kind == 3) {
                value = Refinement && ch == groups + 2 * cc ? shift : 0.f;
            } else if (valid) {
                const int64_t r = row - x + int(xr);
                if (kind) {
                    value = __half2float(right[r * cc]);
                } else {
                    const Half8 v = load_group(right + r * groups * width, width);
#pragma unroll
                    for (int j = 0; j < 8; ++j) value += __half2float(left.h[j]) * __half2float(v.h[j]);
                    value /= float(width);
                }
            }
            *o = Out(value);
        }
    }
}

#define ENTRY(name, T, STAGE) \
extern "C" __global__ void name(const half* gl, const half* gr, const half* cl, const half* cr, \
        const float* samples, T* out, int groups, int width, int cc, int channels, int d, int h, int w, int64_t total) { \
    volume<T, STAGE>(gl, gr, cl, cr, samples, out, groups, width, cc, channels, d, h, w, total); \
}
ENTRY(coarse_half, half, false)
ENTRY(coarse_float, float, false)
ENTRY(refinement, half, true)

// Cas-GwcNet samples fractional disparities with a zero-padded bilinear grid, in correlation groups of 8 channels.
// One thread per pixel and output channel loops over the disparity planes: the index math and the left features once
// per pixel, a group's four bilinear taps as four 16-byte loads, neighbouring taps from L1.
__device__ __forceinline__ float blend(float a, float b, float e, float f, float dx, float dy) {
    return a * ((1.f - dx) * (1.f - dy)) + b * (dx * (1.f - dy)) + e * ((1.f - dx) * dy) + f * (dx * dy);
}

__device__ __forceinline__ float tap(const half* p, bool ok) { return ok ? __half2float(*p) : 0.f; }

extern "C" __global__ void cascade_groups8(const half* left_gwc, const half* right_gwc, const half* left,
        const half* right, const float* samples, half* out, int groups, int cg, int cc, int d, int h, int w,
        int64_t sb, int64_t sd, int64_t sy, int64_t sx, int64_t total, float inv_y, float inv_x, float scale) {
    const int channels = groups + 2 * cc;
    const int64_t hw = int64_t(h) * w;
    for (int64_t t = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; t < total; t += int64_t(gridDim.x) * blockDim.x) {
        const int64_t column = t / channels, b = column / hw, pixel = column % hw;
        const int ch = int(t % channels), y = int(pixel / w), x = int(pixel % w);
        const float gy = __fsub_rn(__fmul_rn(float(y), inv_y), 1.f);
        const float yr = ((gy + 1.f) * .5f) * (h - 1);
        const bool row_ok = yr > -1.f && yr < h;
        const int yi = row_ok ? __float2int_rd(yr) : -2;
        const float dy_row = row_ok ? yr - yi : 0.f;
        const bool y0 = yi >= 0 && yi < h, y1 = yi + 1 >= 0 && yi + 1 < h;
        const int64_t row0 = int64_t(y0 ? yi : 0) * w, row1 = int64_t(y1 ? yi + 1 : 0) * w;
        const int kind = ch >= groups + cc ? 2 : ch >= groups ? 1 : 0;  // 0 correlation, 1 left, 2 right
        const half* base;  // the right plane of this channel (kind 0, 2); kind 1: the left value
        float own = 0.f;
        if (kind == 2) {
            base = right + b * hw * cc + (ch - groups - cc);
        } else if (kind == 1) {
            own = __half2float(left[(b * hw + pixel) * cc + ch - groups]);
            base = nullptr;
        } else {
            base = right_gwc + b * hw * cg + ch * 8;
        }
        float lf[8];  // the group's left features (8 channels), converted once
        if (kind == 0) {
            const Half8 lv = load8(left_gwc + (b * hw + pixel) * cg + ch * 8, true);
#pragma unroll
            for (int j = 0; j < 8; ++j) lf[j] = __half2float(lv.h[j]);
        }
        half* o = out + (b * d * hw + pixel) * channels + ch;
        const float* sp = samples + b * sb + y * sy + x * sx;
        for (int z = 0; z < d; ++z, o += hw * channels) {
            const float shift = sp[z * sd];
            const float gx = __fsub_rn(__fmul_rn(__fsub_rn(float(x), shift), inv_x), 1.f);
            const float xr = ((gx + 1.f) * .5f) * (w - 1);
            const bool sample = row_ok && xr > -1.f && xr < w;
            const int xi = sample ? __float2int_rd(xr) : -2;
            const float dx = sample ? xr - xi : 0.f, dy = sample ? dy_row : 0.f;
            const bool keep = !groups || float(x) >= shift;
            const bool x0 = xi >= 0 && xi < w, x1 = xi + 1 >= 0 && xi + 1 < w;
            const int64_t col0 = x0 ? xi : 0, col1 = x1 ? xi + 1 : 0;
            float val = 0.f;
            if (kind == 2) {
                if (sample)
                    val = blend(tap(base + (row0 + col0) * cc, y0 && x0), tap(base + (row0 + col1) * cc, y0 && x1),
                                tap(base + (row1 + col0) * cc, y1 && x0), tap(base + (row1 + col1) * cc, y1 && x1),
                                dx, dy);
            } else if (keep) {
                if (kind == 1) {
                    val = own;
                } else if (sample) {
                    const Half8 a = load8(base + (row0 + col0) * cg, y0 && x0);
                    const Half8 bb = load8(base + (row0 + col1) * cg, y0 && x1);
                    const Half8 e = load8(base + (row1 + col0) * cg, y1 && x0);
                    const Half8 f = load8(base + (row1 + col1) * cg, y1 && x1);
                    float sum = 0.f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float v = blend(__half2float(a.h[j]), __half2float(bb.h[j]), __half2float(e.h[j]),
                                              __half2float(f.h[j]), dx, dy);
                        const float weighted = __fmul_rn(lf[j], v);
                        sum += weighted;
                    }
                    val = sum / 8;
                }
            }
            *o = __float2half_rn(val * scale);
        }
    }
}
