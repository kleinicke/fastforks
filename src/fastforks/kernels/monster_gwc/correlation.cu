// RT-MonSter++'s volume, lookups and input, on fp16 channels-last features of C channels.
#include <cuda_fp16.h>
#include <stdint.h>

constexpr int C = 96, GROUPS = 8;

struct Row {  // the channels of a pixel
    uint4 v[C / 8];
    __device__ __forceinline__ explicit Row(const half* p) {
#pragma unroll
        for (int i = 0; i < C / 8; ++i) v[i] = reinterpret_cast<const uint4*>(p)[i];
    }
    __device__ __forceinline__ float2 pair(int i) const {
        const uint4& u = v[i / 4];
        const uint32_t t = i % 4 == 0 ? u.x : i % 4 == 1 ? u.y : i % 4 == 2 ? u.z : u.w;
        return __half22float2(*reinterpret_cast<const __half2*>(&t));
    }
};

__device__ __forceinline__ uint32_t halves(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// A column of the right image on one pixel's grid row: per group the product of the left pixel and the column's two
// rows, weighted. Zeros outside the image.
struct Column {
    int x;
    float dot[GROUPS];
    __device__ __forceinline__ void read(const Row& left, const half* top, bool on0, bool on1, float w0, float w1,
                                         int at, int w) {
        x = at;
        float sum[GROUPS] = {};
        if (at >= 0 && at < w) {
            const half* p = top + int64_t(at) * C;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                if (!(s ? on1 : on0)) continue;
                const Row r(p + s * int64_t(w) * C);
                const float weight = s ? w1 : w0;
#pragma unroll
                for (int g = 0; g < GROUPS; ++g) {
                    float d = 0.f;
#pragma unroll
                    for (int i = g * (C / GROUPS / 2); i < (g + 1) * (C / GROUPS / 2); ++i) {
                        const float2 a = left.pair(i), b = r.pair(i);
                        d = fmaf(a.x, b.x, d);
                        d = fmaf(a.y, b.y, d);
                    }
                    sum[g] = fmaf(d, weight, sum[g]);
                }
            }
        }
#pragma unroll
        for (int g = 0; g < GROUPS; ++g) dot[g] = sum[g];
    }
};

// Upstream's local group-wise volume: out [B, D, H, W, 8] fp16 = per group the mean product of the left pixel and the
// right image at x - d, for the D disparities from max(disp - D / 2 * step, 0) on, `step` apart (up to w), 0 where d > x.
// The grid maps coordinates with (size - 1) and samples them with align_corners=false, zeros outside: both kept. The
// interpolation is linear, so the products are taken with the columns of the right image and interpolated; the next
// disparity mostly shares one. One thread per pixel.
extern "C" __global__ void local_volume(const half* __restrict__ left, const half* __restrict__ right,
        const float* __restrict__ disp, half* __restrict__ out, float step, int D, int h, int w, int64_t count) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += int64_t(gridDim.x) * blockDim.x) {
        const int x = i % w, y = (i / w) % h;
        const int64_t b = i / (int64_t(h) * w), plane = int64_t(h) * w;
        const float low = fmaxf(disp[i] - D * .5f * step, 0.f);
        const float high = fminf(low + (D - 1) * step, float(w)), each = (high - low) / (D - 1);
        const float ny = float(y) * (2.f / (h - 1)) - 1.f, py = ((ny + 1.f) * h - 1.f) * .5f;
        const int y0 = int(floorf(py));
        const float wy = py - y0;
        const bool on0 = y0 >= 0 && y0 < h, on1 = y0 + 1 >= 0 && y0 + 1 < h;
        const half* top = right + (b * plane + int64_t(y0) * w) * C;
        const Row l(left + i * C);
        Column c0, c1;  // the columns x0 and x0 + 1
        c0.x = c1.x = -3;
#pragma unroll
        for (int g = 0; g < GROUPS; ++g) c0.dot[g] = c1.dot[g] = 0.f;
        for (int k = 0; k < D; ++k) {
            const float d = low + k * each;
            float v[GROUPS] = {};
            if (isfinite(d) && x >= d) {
                const float nx = (x - d) * (2.f / (w - 1)) - 1.f, px = ((nx + 1.f) * w - 1.f) * .5f;
                if (px > -1.f && px < w) {
                    const int x0 = int(floorf(px));
                    const float wx = px - x0;
                    if (c0.x == x0 + 1) c1 = c0;
                    else if (c1.x != x0 + 1) c1.read(l, top, on0, on1, 1.f - wy, wy, x0 + 1, w);
                    if (c0.x != x0) c0.read(l, top, on0, on1, 1.f - wy, wy, x0, w);
#pragma unroll
                    for (int g = 0; g < GROUPS; ++g)
                        v[g] = fmaf(c1.dot[g], wx, c0.dot[g] * (1.f - wx)) * (1.f / (C / GROUPS));
                }
            }
            reinterpret_cast<uint4*>(out)[(b * D + k) * plane + i - b * plane] =
                make_uint4(halves(v[0], v[1]), halves(v[2], v[3]), halves(v[4], v[5]), halves(v[6], v[7]));
        }
    }
}

// The lookup of an update: rows `stride` apart of [8 channels x T bins of `volume` | T products left x right(x - d)],
// T = 2 R + 1 disparities d around disp, zero-padded to a multiple of 8. `volume` [B, D, H, W, 8]: around bin D / 2
// (`local`) or bin disp. Linear, the borders repeated. One thread per pixel.
template <int R>
__device__ __forceinline__ void lookup(const half* __restrict__ volume, const half* __restrict__ left,
        const half* __restrict__ right, const float* __restrict__ disp, half* __restrict__ out, int stride, int D,
        int local, int h, int w, int64_t count) {
    constexpr int T = 2 * R + 1, WIDTH = (T * (GROUPS + 1) + 7) / 8 * 8;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += int64_t(gridDim.x) * blockDim.x) {
        const int x = i % w;
        const int64_t plane = int64_t(h) * w, b = i / plane;
        const uint4* bins = reinterpret_cast<const uint4*>(volume) + b * D * plane + i - b * plane;
        const float d = disp[i], at = floorf(d), wd = d - at;
        float v[WIDTH] = {};
        {
            float a[GROUPS] = {}, c[GROUPS];
#pragma unroll
            for (int t = 0; t < T + 1; ++t) {  // the bins around: T of them, or T + 1 to interpolate
                if (local && t == T) break;
                const int z = min(max((local ? D / 2 : int(at)) + t - R, 0), D - 1);
                const uint4 u = bins[z * plane];
                const uint32_t s[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                for (int g = 0; g < GROUPS; g += 2) {
                    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&s[g / 2]));
                    c[g] = f.x;
                    c[g + 1] = f.y;
                }
#pragma unroll
                for (int g = 0; g < GROUPS; ++g) {
                    if (local) {
                        if (t < T) v[g * T + t] = c[g];
                    } else if (t) {
                        v[g * T + t - 1] = fmaf(c[g], wd, a[g] * (1.f - wd));
                    }
                    a[g] = c[g];
                }
            }
        }
        const Row l(left + i * C);
        const float px = x - d, x0 = floorf(px), wx = px - x0;
        const half* row = right + (i - x) * C;
        float last = 0.f;
#pragma unroll
        for (int t = 0; t < T + 1; ++t) {
            const Row r(row + int64_t(min(max(int(x0) + t - R, 0), w - 1)) * C);
            float s = 0.f;
#pragma unroll
            for (int j = 0; j < C / 2; ++j) {
                const float2 a = l.pair(j), c = r.pair(j);
                s = fmaf(a.x, c.x, s);
                s = fmaf(a.y, c.y, s);
            }
            if (t) v[GROUPS * T + t - 1] = fmaf(s, wx, last * (1.f - wx));
            last = s;
        }
        uint4* to = reinterpret_cast<uint4*>(out + i * stride);
#pragma unroll
        for (int j = 0; j < WIDTH; j += 8)
            to[j / 8] = make_uint4(halves(v[j], v[j + 1]), halves(v[j + 2], v[j + 3]), halves(v[j + 4], v[j + 5]),
                                   halves(v[j + 6], v[j + 7]));
    }
}

extern "C" __global__ void lookup2(const half* volume, const half* left, const half* right, const float* disp,
        half* out, int stride, int D, int local, int h, int w, int64_t count) {
    lookup<2>(volume, left, right, disp, out, stride, D, local, h, w, count);
}
extern "C" __global__ void lookup4(const half* volume, const half* left, const half* right, const float* disp,
        half* out, int stride, int D, int local, int h, int w, int64_t count) {
    lookup<4>(volume, left, right, disp, out, stride, D, local, h, w, count);
}

// The monocular network's input [2N, 3, S, S] fp16 of the images l, r [N, 3, H, W] fp32 (0..1): padded (edges
// repeated) to Hp x Wp, resized to M x M, normalised and resized to S x S, both bilinear with aligned corners.
struct Tap {
    int i, j;
    float w;
    __device__ __forceinline__ Tap(int at, int from, int to) {
        const float p = at * (float(from - 1) / float(to - 1));
        i = min(int(p), from - 1);
        j = min(i + 1, from - 1);
        w = p - i;
    }
};

extern "C" __global__ void mono_input(const float* __restrict__ l, const float* __restrict__ r,
        half* __restrict__ out, int64_t N, int H, int W, int Hp, int Wp, int top, int left, int M, int S) {
    const float mean[3] = {0.485f, 0.456f, 0.406f}, std[3] = {0.229f, 0.224f, 0.225f};
    const int64_t plane = int64_t(S) * S;
    for (int64_t p = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; p < 2 * N * plane; p += int64_t(gridDim.x) * blockDim.x) {
        const int64_t b = p / plane, q = p - b * plane;
        const float* img = b < N ? l + b * 3 * H * W : r + (b - N) * 3 * H * W;
        const Tap y(q / S, M, S), x(q % S, M, S);
        float sum[3] = {};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const Tap v(k & 2 ? y.j : y.i, Hp, M), u(k & 1 ? x.j : x.i, Wp, M);
            const float weight = (k & 2 ? y.w : 1.f - y.w) * (k & 1 ? x.w : 1.f - x.w);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int row = min(max((e & 2 ? v.j : v.i) - top, 0), H - 1), col = min(max((e & 1 ? u.j : u.i) - left, 0), W - 1);
                const float each = weight * (e & 2 ? v.w : 1.f - v.w) * (e & 1 ? u.w : 1.f - u.w);
#pragma unroll
                for (int c = 0; c < 3; ++c) sum[c] = fmaf(img[(int64_t(c) * H + row) * W + col], each, sum[c]);
            }
        }
#pragma unroll
        for (int c = 0; c < 3; ++c) out[(b * 3 + c) * plane + q] = __float2half((sum[c] - mean[c]) / std[c]);
    }
}

// RT-MonSter++ feature error: out = warp(right, disp) - left, written as fp16 into a channels-last slice. Same
// arithmetic as the fp32 path (`warp`: grid x = 2 ((x - disp) / (w - 1)) - 1, y = 2 (y / (h - 1)) - 1, grid_sample
// bilinear, border padding, align_corners=false; then the fp32 subtraction rounded to fp16). right / left: fp16
// channels-last contiguous [B, H, W, C]; disp fp32 [B, 1, H, W]; out: pixel stride ostride (elements); one thread
// per (pixel, 8 channels), C % 8 == 0.
__device__ __forceinline__ void add8(float* acc, const half* p, bool ok, float wgt) {
    if (!ok) return;
    uint4 u = *reinterpret_cast<const uint4*>(p);
    const __half2* h2 = reinterpret_cast<const __half2*>(&u);
    #pragma unroll
    for (int t = 0; t < 4; t++) {
        float2 f = __half22float2(h2[t]);
        acc[2*t] = fmaf(f.x, wgt, acc[2*t]);
        acc[2*t+1] = fmaf(f.y, wgt, acc[2*t+1]);
    }
}

extern "C" __global__ void warp_sub(const half* __restrict__ right, const half* __restrict__ left,
        const float* __restrict__ disp, half* out, int ostride, int C, int h, int w, int64_t count) {
    int c8 = C / 8;
    for (int64_t i = int64_t(blockIdx.x)*blockDim.x+threadIdx.x; i < count; i += int64_t(gridDim.x)*blockDim.x) {
        int q = int(i % c8);
        int64_t p = i / c8;
        int x = int(p % w), y = int((p / w) % h);
        int64_t b = p / (int64_t(w) * h);
        float gx = __fsub_rn(__fmul_rn(2.f, __fdiv_rn(__fsub_rn(float(x), disp[p]), float(w - 1))), 1.f);
        float gy = __fsub_rn(__fmul_rn(2.f, __fdiv_rn(float(y), float(h - 1))), 1.f);
        float ix = ((gx + 1.f) * w - 1.f) / 2.f, iy = ((gy + 1.f) * h - 1.f) / 2.f;
        ix = fminf(float(w - 1), fmaxf(ix, 0.f));
        iy = fminf(float(h - 1), fmaxf(iy, 0.f));
        int x0 = int(floorf(ix)), y0 = int(floorf(iy)), x1 = x0 + 1, y1 = y0 + 1;
        float nw = (x1 - ix) * (y1 - iy), ne = (ix - x0) * (y1 - iy), sw = (x1 - ix) * (iy - y0),
              se = (ix - x0) * (iy - y0);
        bool bx1 = x1 < w, by1 = y1 < h;
        const half* r0 = right + ((b * h + y0) * w + x0) * C + q * 8;
        int64_t ry = int64_t(w) * C;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        add8(acc, r0, true, nw);
        add8(acc, r0 + C, bx1, ne);
        add8(acc, r0 + ry, by1, sw);
        add8(acc, r0 + ry + C, bx1 && by1, se);
        uint4 lu = *reinterpret_cast<const uint4*>(left + p * C + q * 8);
        const __half2* l2 = reinterpret_cast<const __half2*>(&lu);
        uint4 o;
        __half2* o2 = reinterpret_cast<__half2*>(&o);
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            float2 l = __half22float2(l2[t]);
            o2[t] = __floats2half2_rn(acc[2*t] - l.x, acc[2*t+1] - l.y);
        }
        *reinterpret_cast<uint4*>(out + p * ostride + q * 8) = o;
    }
}
