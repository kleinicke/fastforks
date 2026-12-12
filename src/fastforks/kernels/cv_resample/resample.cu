#include <stdint.h>
#include <math.h>
#include <cuda_fp16.h>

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

// Line art's output layer: ReflectionPad2d(3) + Conv2d(64 -> 1, 7x7) + bias + Sigmoid of a channels-last fp16 map
// `x` [b, h, w, 64]; `wt` the float32 weights [49 taps][64 channels], `bias` one float. An 8-lane group computes a
// strip of kStrip outputs along a row, each lane 8 channels (one 16-byte load per input pixel, coalesced): per kernel
// row the 7 x 8 weights sit in registers and each of the kStrip + 6 input pixels feeds up to 7 outputs. fp32 sums,
// a shuffle reduction; the conv rounded to fp16 (cuDNN's output), the sigmoid of that in fp32 rounded to fp16.
// out [b, h, w] fp16.
constexpr int kStrip = 8;

extern "C" __global__ void conv7_to1_sigmoid(const __half* x, const float* wt, const float* bias, __half* out, int b,
                                             int h, int w) {
    __shared__ float ws[49 * 64];
    for (int i = threadIdx.x; i < 49 * 64; i += blockDim.x) ws[i] = wt[i];
    __syncthreads();
    const int strips = (w + kStrip - 1) / kStrip;
    const int64_t count = int64_t(b) * h * strips;
    const int64_t mine = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 3;
    const int64_t strip = mine < count ? mine : count - 1;  // the tail lanes compute a copy: full-warp shuffles
    const int lane = threadIdx.x & 7;
    const int x0 = int(strip % strips) * kStrip;
    const int64_t r = strip / strips;  // image * h + row
    const int oy = int(r % h);
    const __half* img = x + (r / h) * h * w * 64 + lane * 8;
    float acc[kStrip];
#pragma unroll
    for (int o = 0; o < kStrip; ++o) acc[o] = 0.f;
    for (int dy = 0; dy < 7; ++dy) {
        const __half* line = img + int64_t(reflect101(oy - 3 + dy, h)) * w * 64;
        float wk[7][8];
#pragma unroll
        for (int dx = 0; dx < 7; ++dx) {
            const float4* q = reinterpret_cast<const float4*>(ws + (dy * 7 + dx) * 64 + lane * 8);
            const float4 a = q[0], c = q[1];
            wk[dx][0] = a.x, wk[dx][1] = a.y, wk[dx][2] = a.z, wk[dx][3] = a.w;
            wk[dx][4] = c.x, wk[dx][5] = c.y, wk[dx][6] = c.z, wk[dx][7] = c.w;
        }
#pragma unroll
        for (int k = 0; k < kStrip + 6; ++k) {
            const int ix = reflect101(min(x0 - 3 + k, w + 2), w);
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(line + int64_t(ix) * 64));
            const __half2* hv = reinterpret_cast<const __half2*>(&v);
            float f[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 t = __half22float2(hv[j]);
                f[2 * j] = t.x, f[2 * j + 1] = t.y;
            }
#pragma unroll
            for (int dx = 0; dx < 7; ++dx) {
                const int o = k - dx;
                if (o < 0 || o >= kStrip) continue;
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[o] = fmaf(f[j], wk[dx][j], acc[o]);
            }
        }
    }
#pragma unroll
    for (int o = 0; o < kStrip; ++o) {
        float v = acc[o];
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (lane == o && mine < count && x0 + o < w) {
            const float conv = __half2float(__float2half_rn(v + bias[0]));
            out[r * w + x0 + o] = __float2half_rn(1.f / (1.f + expf(-conv)));
        }
    }
}

extern "C" __global__ void u8_levels(const float* src, float* dst, int64_t count) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += int64_t(blockDim.x) * gridDim.x)
        dst[i] = fminf(255.f, fmaxf(0.f, nearbyintf(src[i] * 255.f)));
}
