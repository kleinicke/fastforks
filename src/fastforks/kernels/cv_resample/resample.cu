#include <stdint.h>
#include <math.h>

template<typename T>
__device__ void resize(const float* src, const int64_t* xs, const T* wx, const int64_t* ys,
                      const T* wy, float* dst, int h, int w, int oh, int ow, int nx, int ny,
                      int rounding, int64_t count) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += int64_t(blockDim.x) * gridDim.x) {
        const int64_t col = (i % ow) * nx;
        const int64_t row = ((i / ow) % oh) * ny;
        const float* plane = src + (i / ow / oh) * h * w;
        T accum = 0;
        for (int y = 0; y < ny; ++y) {
            const float* line = plane + ys[row + y] * w;
            T horizontal = 0;
            for (int x = 0; x < nx; ++x) horizontal += T(line[xs[col + x]]) * wx[col + x];
            accum += horizontal * wy[row + y];
        }
        if (rounding) accum = min(T(255), max(T(0), rounding == 1 ? nearbyint(accum) : floor(accum + T(0.5))));
        dst[i] = float(accum);
    }
}

#define RESIZE(name, T) extern "C" __global__ void name(const float* src, const int64_t* xs, const T* wx, \
    const int64_t* ys, const T* wy, float* dst, int h, int w, int oh, int ow, int nx, int ny, int rounding, int64_t n) { \
    resize(src, xs, wx, ys, wy, dst, h, w, oh, ow, nx, ny, rounding, n); }

RESIZE(cv_cubic, double)
RESIZE(cv_area, float)

// cv_cubic with uint8 rounding: fp32 sums, and the float64 ones (cv_cubic's) only where the fp32 sum lies within
// kTie of a rounding tie (x.5). Elsewhere both round to the same level: 16 taps of levels <= 255 with weights summing
// to <= ~1.27 in absolute value along each axis leave the fp32 sum within ~4e-4 of the float64 one. GPUs without
// full-rate float64 (consumer and Jetson parts) run cv_cubic at the float64 rate.
extern "C" __global__ void cv_cubic_lv(const float* src, const int64_t* xs, const double* wx, const int64_t* ys,
                                       const double* wy, const float* wxf, const float* wyf, float* dst, int h, int w,
                                       int oh, int ow, int nx, int ny, int64_t count) {
    constexpr float kTie = 2e-3f;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += int64_t(blockDim.x) * gridDim.x) {
        const int64_t pr = i / ow;  // plane row
        const int ox = int(i - pr * ow);
        const int64_t p = pr / oh;
        const int oy = int(pr - p * oh);
        const int col = ox * nx, row = oy * ny;
        const float* plane = src + p * h * w;
        float accum = 0.f;
        for (int y = 0; y < ny; ++y) {
            const float* line = plane + int(ys[row + y]) * w;
            float horizontal = 0.f;
            for (int x = 0; x < nx; ++x) horizontal = fmaf(__ldg(line + int(xs[col + x])), wxf[col + x], horizontal);
            accum = fmaf(horizontal, wyf[row + y], accum);
        }
        if (fabsf(accum - floorf(accum) - 0.5f) < kTie) {
            double a = 0;
            for (int y = 0; y < ny; ++y) {
                const float* line = plane + ys[row + y] * w;
                double horizontal = 0;
                for (int x = 0; x < nx; ++x) horizontal += double(line[xs[col + x]]) * wx[col + x];
                a += horizontal * wy[row + y];
            }
            dst[i] = float(min(255.0, max(0.0, nearbyint(a))));
        } else {
            dst[i] = fminf(255.f, fmaxf(0.f, nearbyintf(accum)));
        }
    }
}

// Anyline's line art: `(gaussian(x) - x).amin(channels).clamp(0, 255)` with the 17-tap blur as F.pad(reflect) +
// F.conv2d(groups=c) compute it on CUDA float32 (PyTorch's generic depthwise kernel: one fma chain per output from
// 0 in tap order), bit for bit. blur17_h: the horizontal pass of `planes` [h, w] planes; reflect-101 borders.
__device__ __forceinline__ int reflect101(int i, int n) { return i < 0 ? -i : (i >= n ? 2 * n - 2 - i : i); }

extern "C" __global__ void blur17_h(const float* x, const float* k, float* out, int planes, int h, int w) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int line = blockIdx.y;  // plane * h + row
    if (col >= w || line >= planes * h) return;
    const float* src = x + (int64_t)line * w;
    float v = 0.f;
#pragma unroll
    for (int t = 0; t < 17; ++t) v = fmaf(__ldg(k + t), __ldg(src + reflect101(col - 8 + t, w)), v);
    out[(int64_t)line * w + col] = v;
}

// The vertical pass of blur17_h's output `hb` [b, c, h, w], minus `x`, the minimum over the c channels, clamped to
// [0, 255]: out [b, h, w].
extern "C" __global__ void blur17_v_min(const float* hb, const float* x, const float* k, float* out, int b, int c,
                                        int h, int w) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int line = blockIdx.y;  // image * h + row
    if (col >= w || line >= b * h) return;
    const int n = line / h, row = line - n * h;
    float m = INFINITY;
    for (int ch = 0; ch < c; ++ch) {
        const int64_t plane = ((int64_t)n * c + ch) * h;
        float v = 0.f;
#pragma unroll
        for (int t = 0; t < 17; ++t) v = fmaf(__ldg(k + t), __ldg(hb + (plane + reflect101(row - 8 + t, h)) * w + col), v);
        m = fminf(m, v - x[(plane + row) * w + col]);
    }
    out[(int64_t)line * w + col] = fminf(255.f, fmaxf(0.f, m));
}

extern "C" __global__ void u8_levels(const float* src, float* dst, int64_t count) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += int64_t(blockDim.x) * gridDim.x)
        dst[i] = fminf(255.f, fmaxf(0.f, nearbyintf(src[i] * 255.f)));
}
