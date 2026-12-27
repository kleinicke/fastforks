#include <cuda_fp16.h>
#include <stdint.h>

// cat([bilinear(x, skip size), skip], 1), NHWC fp16, one pack of channels per thread (T: 8 halves, or 2 for other widths and
// alignments): blocks of `packs * R` threads cover R output pixels of one output row (grid: row blocks, output rows, batch), so
// the source coordinates are computed once per pixel, without divisions of an index.
// The blends `(1 - t) * a + t * b` say which product is fused into the sum; left to the compiler, it differs between GPUs.

__device__ __forceinline__ float2 blend_fa(float2 a, float2 b, float t) {  // fma(t, b, (1 - t) * a)
    const float s = 1.f - t;
    return {__fmaf_rn(t, b.x, __fmul_rn(s, a.x)), __fmaf_rn(t, b.y, __fmul_rn(s, a.y))};
}

__device__ __forceinline__ float2 blend_fb(float2 a, float2 b, float t) {  // fma(1 - t, a, t * b)
    const float s = 1.f - t;
    return {__fmaf_rn(s, a.x, __fmul_rn(t, b.x)), __fmaf_rn(s, a.y, __fmul_rn(t, b.y))};
}

// c, k: channel packs of the upsampled map and of the skip
template <typename T>
__device__ __forceinline__ void resize_cat(const T* input, const T* skip, T* out, int h, int w, int oh, int ow, int c, int k) {
    const int packs = c + k, rows = blockDim.x / packs, pack = threadIdx.x % packs;
    const int n = blockIdx.z, oy = blockIdx.y, ox = blockIdx.x * rows + threadIdx.x / packs;
    if (ox >= ow) return;
    const int64_t pixel = ((int64_t)n * oh + oy) * ow + ox;
    if (pack >= c) {
        out[pixel * packs + pack] = skip[pixel * k + pack - c];
        return;
    }
    const float fy = fmaxf(0.f, (float(h) / oh) * (float(oy) + .5f) - .5f);
    const float fx = fmaxf(0.f, (float(w) / ow) * (float(ox) + .5f) - .5f);
    const int y0 = int(fy), x0 = int(fx), x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
    const T* base = input + (int64_t)n * h * w * c + pack;
    const T v00 = base[((int64_t)y0 * w + x0) * c], v01 = base[((int64_t)y0 * w + x1) * c];
    const T v10 = base[((int64_t)y1 * w + x0) * c], v11 = base[((int64_t)y1 * w + x1) * c];
    const half2 *p00 = reinterpret_cast<const half2*>(&v00), *p01 = reinterpret_cast<const half2*>(&v01);
    const half2 *p10 = reinterpret_cast<const half2*>(&v10), *p11 = reinterpret_cast<const half2*>(&v11);
    T o;
    half2* po = reinterpret_cast<half2*>(&o);
#pragma unroll
    for (int j = 0; j < int(sizeof(T) / sizeof(half2)); ++j) {
        const float2 a = blend_fa(__half22float2(p00[j]), __half22float2(p01[j]), fx - x0);
        const float2 b = blend_fb(__half22float2(p10[j]), __half22float2(p11[j]), fx - x0);
        const float2 r = blend_fb(a, b, fy - y0);
        po[j] = __floats2half2_rn(r.x, r.y);
    }
    out[pixel * packs + pack] = o;
}

extern "C" __global__ void resize_cat8(const uint4* input, const uint4* skip, uint4* out, int h, int w, int oh, int ow, int c,
                                       int k) {
    resize_cat(input, skip, out, h, w, oh, ow, c, k);
}
extern "C" __global__ void resize_cat2(const half2* input, const half2* skip, half2* out, int h, int w, int oh, int ow, int c,
                                       int k) {
    resize_cat(input, skip, out, h, w, oh, ow, c, k);
}
