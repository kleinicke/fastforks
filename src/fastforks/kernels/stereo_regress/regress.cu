#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

// Upstream stereo test tail in one pass: F.interpolate(cost [B, 1, d, h, w], [D, H, W], "trilinear",
// align_corners=False) -> softmax over D -> sum(p * disparity). One thread per output pixel: the bilinear (y, x)
// values of the d low-resolution disparities go to the thread's shared-memory column (same expression as PyTorch's
// upsample_trilinear3d_out_frame), then two passes over the D upsampled values: max, then exp sums.
// `values` (float32, strided [B, D, H, W]) are per-pixel disparities, or null for disparity = index.

__device__ __forceinline__ float load(const half* p) { return __half2float(*p); }
__device__ __forceinline__ float load(const float* p) { return *p; }

__device__ __forceinline__ float source(float scale, int dst) {  // area_pixel_compute_source_index, no align
    const float s = scale * (dst + 0.5f) - 0.5f;
    return s < 0.f ? 0.f : s;
}

template <typename T>
__device__ void run(const T* cost, const float* values, float* out, int d, int h, int w, int D, int H, int W,
                    int64_t total, int64_t sb, int64_t sd, int64_t sy, int64_t sx, int64_t vb, int64_t vd,
                    int64_t vy, int64_t vx, float rd, float rh, float rw) {
    extern __shared__ float column[];
    const int step = blockDim.x;
    float* a = column + threadIdx.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += int64_t(gridDim.x) * step) {
        const int x = i % W, y = i / W % H;
        const int64_t b = i / (int64_t(H) * W);
        const float hr = source(rh, y), wr = source(rw, x);
        const int h1 = hr, w1 = wr;
        const int64_t h1p = h1 < h - 1 ? sy : 0, w1p = w1 < w - 1 ? sx : 0;
        const float h1l = hr - h1, h0l = 1.f - h1l, w1l = wr - w1, w0l = 1.f - w1l;
        const T* p = cost + b * sb + h1 * sy + w1 * sx;
        for (int t = 0; t < d; ++t, p += sd)
            a[t * step] = h0l * (w0l * load(p) + w1l * load(p + w1p)) +
                          h1l * (w0l * load(p + h1p) + w1l * load(p + h1p + w1p));
        float m = -INFINITY;
        for (int o = 0; o < D; ++o) {
            const float tr = source(rd, o);
            const int t1 = tr;
            const int t1p = t1 < d - 1 ? step : 0;
            const float t1l = tr - t1, t0l = 1.f - t1l;
            m = fmaxf(m, t0l * a[t1 * step] + t1l * a[t1 * step + t1p]);
        }
        const float* v = values ? values + b * vb + y * vy + x * vx : nullptr;
        float s = 0.f, sv = 0.f;
        for (int o = 0; o < D; ++o) {
            const float tr = source(rd, o);
            const int t1 = tr;
            const int t1p = t1 < d - 1 ? step : 0;
            const float t1l = tr - t1, t0l = 1.f - t1l;
            const float e = expf(t0l * a[t1 * step] + t1l * a[t1 * step + t1p] - m);
            s += e;
            sv += e * (v ? v[o * vd] : float(o));
        }
        out[i] = sv / s;
    }
}

#define ENTRY(name, T)                                                                                            \
    extern "C" __global__ void name(const T* cost, const float* values, float* out, int d, int h, int w, int D,  \
                                    int H, int W, int64_t total, int64_t sb, int64_t sd, int64_t sy, int64_t sx, \
                                    int64_t vb, int64_t vd, int64_t vy, int64_t vx, float rd, float rh,          \
                                    float rw) {                                                                   \
        run<T>(cost, values, out, d, h, w, D, H, W, total, sb, sd, sy, sx, vb, vd, vy, vx, rd, rh, rw);          \
    }
ENTRY(upsample_soft_argmax_half, half)
ENTRY(upsample_soft_argmax_float, float)
