#include <cuda_fp16.h>
#include <stdint.h>

// PyTorch's upsample_bilinear2d (both align_corners modes) on fp16 NHWC, one 16-byte channel pack (8 halves) per
// thread: blocks of `packs * R` threads cover R output pixels of one output row (grid: pixel blocks, output rows,
// batch), so the source coordinates come once per pixel without index divisions and every load / store is 16 bytes.
// The arithmetic is that of upsample_bilinear2d_nhwc_out_frame (area_pixel_compute_source_index, fp32 lambdas,
// `h0l * (w0l * a + w1l * b) + h1l * (w0l * c + w1l * d)`, one rounding to fp16), `rh` / `rw` the host's fp32 scales.
// `out_packs`: the output's pixel stride in packs (`packs` for a whole tensor, more for a channel slice of a wider
// channels-last tensor, as when the resize writes into a concatenation).

__device__ __forceinline__ float src_index(float scale, int dst, int align) {
    if (align) return scale * dst;
    const float s = scale * (dst + .5f) - .5f;
    return s < 0.f ? 0.f : s;
}

extern "C" __global__ void bilinear_cl(const uint4* __restrict__ input, uint4* __restrict__ out, int h, int w, int oh,
                                       int ow, int packs, float rh, float rw, int align, int out_packs) {
    const int rows = blockDim.x / packs;
    const int pack = threadIdx.x % packs;
    const int ox = blockIdx.x * rows + threadIdx.x / packs;
    if (threadIdx.x >= rows * packs || ox >= ow) return;
    const int oy = blockIdx.y, n = blockIdx.z;
    const float hr = src_index(rh, oy, align), wr = src_index(rw, ox, align);
    const int y0 = int(hr), x0 = int(wr);
    const int yp = y0 < h - 1 ? 1 : 0, xp = x0 < w - 1 ? 1 : 0;
    const float h1l = hr - y0, h0l = 1.f - h1l, w1l = wr - x0, w0l = 1.f - w1l;
    const uint4* base = input + (int64_t)n * h * w * packs + pack;
    const uint4 a = base[((int64_t)y0 * w + x0) * packs], b = base[((int64_t)y0 * w + x0 + xp) * packs];
    const uint4 c = base[((int64_t)(y0 + yp) * w + x0) * packs], d = base[((int64_t)(y0 + yp) * w + x0 + xp) * packs];
    const __half2* ha = reinterpret_cast<const __half2*>(&a);
    const __half2* hb = reinterpret_cast<const __half2*>(&b);
    const __half2* hc = reinterpret_cast<const __half2*>(&c);
    const __half2* hd = reinterpret_cast<const __half2*>(&d);
    uint4 r;
    __half2* hr2 = reinterpret_cast<__half2*>(&r);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fa = __half22float2(ha[i]), fb = __half22float2(hb[i]);
        const float2 fc = __half22float2(hc[i]), fd = __half22float2(hd[i]);
        const float vx = h0l * (w0l * fa.x + w1l * fb.x) + h1l * (w0l * fc.x + w1l * fd.x);
        const float vy = h0l * (w0l * fa.y + w1l * fb.y) + h1l * (w0l * fc.y + w1l * fd.y);
        hr2[i] = __floats2half2_rn(vx, vy);
    }
    out[(((int64_t)n * oh + oy) * ow + ox) * out_packs + pack] = r;
}
