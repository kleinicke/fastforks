// PyTorch-exact resizes of NCHW planes: the same float32 operations in the same order as ATen CUDA (torch 2.14), so
// the outputs are bit-equal to F.interpolate(..., mode="bilinear", align_corners=False[, antialias=True]).
//
// bilinear (`upsample_bilinear2d_out_frame`): src = max(scale * (dst + 0.5) - 0.5, 0) with one fma, the second tap
// clamped at the border, the two rows with the low-index multiply-add contraction of ATen (fma(w0, a, w1 * b)).
// `bl_norm_*` first maps every tap v to (v - lo) / den (per image, `minmax_h`), i.e. resizes a min-max normalised map
// without writing it.
// antialias (`upsample_gen2d_aa_out_frame`): per output index the triangle filter span and its normalised weights
// (`aa_table`, as `_compute_weights`), then per pixel the rows of the span reduced along x (stored as the element
// type, as ATen's shared buffer), then along y. `aa_*` can also write per-block maxima of each image (`part`) for a
// following `norm_cl` (u2net: x / max(x), mean / std, fp16 channels-last network input).
#include <cuda_fp16.h>
#include <stdint.h>

template <typename T>
__device__ __forceinline__ float ld(const T* p);
template <>
__device__ __forceinline__ float ld<float>(const float* p) { return __ldg(p); }
template <>
__device__ __forceinline__ float ld<__half>(const __half* p) { return __half2float(__ldg(p)); }

template <typename T>
__device__ __forceinline__ T cvt(float v);
template <>
__device__ __forceinline__ float cvt<float>(float v) { return v; }
template <>
__device__ __forceinline__ __half cvt<__half>(float v) { return __float2half_rn(v); }

template <typename T>
__device__ __forceinline__ float rnd(float v) { return v; }  // a value stored as T and read back
template <>
__device__ __forceinline__ float rnd<__half>(float v) { return __half2float(__float2half_rn(v)); }

// NaN-propagating max / min (torch amax / amin)
__device__ __forceinline__ float nmax(float a, float b) { return (b > a || b != b) && a == a ? b : a; }
__device__ __forceinline__ float nmin(float a, float b) { return (b < a || b != b) && a == a ? b : a; }

// ---------------------------------------------------------------------------------------------------- bilinear

__device__ __forceinline__ void taps(int o, int in, float r, int& i0, int& i1, float& l0, float& l1) {
    float s = __fmaf_rn(r, (float)o + 0.5f, -0.5f);
    s = s < 0.f ? 0.f : s;
    i0 = (int)s;
    i1 = i0 + (i0 < in - 1 ? 1 : 0);
    l1 = __fsub_rn(s, (float)i0);
    l0 = __fsub_rn(1.f, l1);
}

// rows strided over gridDim.x blocks of one row of threads (persistent: an image-sized grid of small tiles is bound by
// block launches, 1024² -> 1080 x 1920 62 -> 20 us), planes over gridDim.y
template <typename TI, typename TO, bool NORM>
__device__ __forceinline__ void bl_impl(const TI* __restrict__ x, TO* __restrict__ y, const float* __restrict__ lo_den,
                                        int planes, int C, int ih, int iw, int oh, int ow, float rh, float rw) {
    long long in_plane = (long long)ih * iw, out_plane = (long long)oh * ow;
    bool copy = ih == oh && iw == ow;  // ATen: a plain copy
    for (int oy = blockIdx.x; oy < oh; oy += gridDim.x) {
        int h0 = oy, h1 = oy;
        float a0 = 1.f, a1 = 0.f;
        if (!copy) taps(oy, ih, rh, h0, h1, a0, a1);
        long long r0 = (long long)h0 * iw, r1 = (long long)h1 * iw;
        for (int ox = threadIdx.x; ox < ow; ox += blockDim.x) {
            int w0 = ox, w1 = ox;
            float b0 = 1.f, b1 = 0.f;
            if (!copy) taps(ox, iw, rw, w0, w1, b0, b1);
            long long o = (long long)oy * ow + ox;
            for (int p = blockIdx.y; p < planes; p += gridDim.y) {
                const TI* q = x + p * in_plane;
                float lo = 0.f, den = 1.f;
                if (NORM) lo = lo_den[2 * (p / C)], den = lo_den[2 * (p / C) + 1];
                if (copy) {
                    float v = ld(q + o);
                    if (NORM) v = __fdiv_rn(__fsub_rn(v, lo), den);
                    y[p * out_plane + o] = cvt<TO>(v);
                    continue;
                }
                float v00 = ld(q + r0 + w0), v01 = ld(q + r0 + w1), v10 = ld(q + r1 + w0), v11 = ld(q + r1 + w1);
                if (NORM) {
                    v00 = __fdiv_rn(__fsub_rn(v00, lo), den);
                    v01 = __fdiv_rn(__fsub_rn(v01, lo), den);
                    v10 = __fdiv_rn(__fsub_rn(v10, lo), den);
                    v11 = __fdiv_rn(__fsub_rn(v11, lo), den);
                }
                float row0 = __fmaf_rn(b0, v00, __fmul_rn(b1, v01));
                float row1 = __fmaf_rn(b0, v10, __fmul_rn(b1, v11));
                y[p * out_plane + o] = cvt<TO>(__fmaf_rn(a0, row0, __fmul_rn(a1, row1)));
            }
        }
    }
}

#define BL_ARGS(TI, TO) \
    const TI *x, TO *y, const float *lo_den, int planes, int C, int ih, int iw, int oh, int ow, float rh, float rw
#define BL_CALL(TI, TO, NORM) bl_impl<TI, TO, NORM>(x, y, lo_den, planes, C, ih, iw, oh, ow, rh, rw)
extern "C" __global__ void __launch_bounds__(256) bl_f(BL_ARGS(float, float)) { BL_CALL(float, float, false); }
extern "C" __global__ void __launch_bounds__(256) bl_h(BL_ARGS(__half, __half)) { BL_CALL(__half, __half, false); }
extern "C" __global__ void __launch_bounds__(256) bl_norm_h(BL_ARGS(__half, float)) { BL_CALL(__half, float, true); }
extern "C" __global__ void __launch_bounds__(256) bl_norm_f(BL_ARGS(float, float)) { BL_CALL(float, float, true); }

// lo_den[2 b] = min, lo_den[2 b + 1] = max(max - min, tiny) of image b (n elements, contiguous); one block per image
template <typename T>
__device__ __forceinline__ void minmax_impl(const T* __restrict__ x, float* __restrict__ lo_den, long long n,
                                            float tiny) {
    const T* p = x + blockIdx.x * n;
    float lo = __int_as_float(0x7f800000), hi = -lo;
    for (long long i = threadIdx.x; i < n; i += blockDim.x) {
        float v = ld(p + i);
        lo = nmin(lo, v);
        hi = nmax(hi, v);
    }
    __shared__ float slo[32], shi[32];
    for (int o = 16; o; o >>= 1) {
        lo = nmin(lo, __shfl_xor_sync(0xffffffffu, lo, o));
        hi = nmax(hi, __shfl_xor_sync(0xffffffffu, hi, o));
    }
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, warps = blockDim.x >> 5;
    if (lane == 0) slo[warp] = lo, shi[warp] = hi;
    __syncthreads();
    if (warp == 0) {
        lo = lane < warps ? slo[lane] : __int_as_float(0x7f800000);
        hi = lane < warps ? shi[lane] : __int_as_float(0xff800000);
        for (int o = 16; o; o >>= 1) {
            lo = nmin(lo, __shfl_xor_sync(0xffffffffu, lo, o));
            hi = nmax(hi, __shfl_xor_sync(0xffffffffu, hi, o));
        }
        if (lane == 0) {
            float d = __fsub_rn(hi, lo);
            lo_den[2 * blockIdx.x] = lo;
            lo_den[2 * blockIdx.x + 1] = d < tiny ? tiny : d;  // clamp_min: NaN stays NaN
        }
    }
}

// half2 loads of an even, 4-byte aligned image (u2net's 320 x 320 map)
__device__ __forceinline__ void minmax_h2(const __half* __restrict__ x, float* __restrict__ lo_den, long long n,
                                          float tiny) {
    const __half2* p = reinterpret_cast<const __half2*>(x + blockIdx.x * n);
    float lo = __int_as_float(0x7f800000), hi = -lo;
    for (long long i = threadIdx.x; i < n / 2; i += blockDim.x) {
        float2 v = __half22float2(__ldg(p + i));
        lo = nmin(nmin(lo, v.x), v.y);
        hi = nmax(nmax(hi, v.x), v.y);
    }
    __shared__ float slo[32], shi[32];
    for (int o = 16; o; o >>= 1) {
        lo = nmin(lo, __shfl_xor_sync(0xffffffffu, lo, o));
        hi = nmax(hi, __shfl_xor_sync(0xffffffffu, hi, o));
    }
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, warps = blockDim.x >> 5;
    if (lane == 0) slo[warp] = lo, shi[warp] = hi;
    __syncthreads();
    if (warp == 0) {
        lo = lane < warps ? slo[lane] : __int_as_float(0x7f800000);
        hi = lane < warps ? shi[lane] : __int_as_float(0xff800000);
        for (int o = 16; o; o >>= 1) {
            lo = nmin(lo, __shfl_xor_sync(0xffffffffu, lo, o));
            hi = nmax(hi, __shfl_xor_sync(0xffffffffu, hi, o));
        }
        if (lane == 0) {
            float d = __fsub_rn(hi, lo);
            lo_den[2 * blockIdx.x] = lo;
            lo_den[2 * blockIdx.x + 1] = d < tiny ? tiny : d;
        }
    }
}

extern "C" __global__ void __launch_bounds__(1024) minmax_h(const __half* x, float* lo_den, long long n, float tiny) {
    if (n % 2 == 0 && reinterpret_cast<uintptr_t>(x) % 4 == 0)
        minmax_h2(x, lo_den, n, tiny);
    else
        minmax_impl(x, lo_den, n, tiny);
}
extern "C" __global__ void __launch_bounds__(1024) minmax_f(const float* x, float* lo_den, long long n, float tiny) {
    minmax_impl(x, lo_den, n, tiny);
}

// float32 bilinear output (oy, ox) of one plane q (ih x iw), as `bl_f` of q converted to float
template <typename TI>
__device__ __forceinline__ float bl_at(const TI* __restrict__ q, int ih, int iw, int oh, int ow, float rh, float rw,
                                       int oy, int ox) {
    if (ih == oh && iw == ow) return ld(q + (long long)oy * iw + ox);
    int h0, h1, w0, w1;
    float a0, a1, b0, b1;
    taps(oy, ih, rh, h0, h1, a0, a1);
    taps(ox, iw, rw, w0, w1, b0, b1);
    const TI *r0 = q + (long long)h0 * iw, *r1 = q + (long long)h1 * iw;
    float row0 = __fmaf_rn(b0, ld(r0 + w0), __fmul_rn(b1, ld(r0 + w1)));
    float row1 = __fmaf_rn(b0, ld(r1 + w0), __fmul_rn(b1, ld(r1 + w1)));
    return __fmaf_rn(a0, row0, __fmul_rn(a1, row1));
}

// min / max over the whole block, in every thread
__device__ __forceinline__ void block_minmax(float& lo, float& hi) {
    __shared__ float slo[32], shi[32];
    for (int o = 16; o; o >>= 1) {
        lo = nmin(lo, __shfl_xor_sync(0xffffffffu, lo, o));
        hi = nmax(hi, __shfl_xor_sync(0xffffffffu, hi, o));
    }
    int t = threadIdx.y * blockDim.x + threadIdx.x, warps = (blockDim.x * blockDim.y) >> 5;
    if ((t & 31) == 0) slo[t >> 5] = lo, shi[t >> 5] = hi;
    __syncthreads();
    lo = slo[0], hi = shi[0];
    for (int i = 1; i < warps; ++i) lo = nmin(lo, slo[i]), hi = nmax(hi, shi[i]);
}

// min-max of a resized single-channel map without writing it (isnet: resize to the image size, then min-max):
// `blmm_*` (grid gridDim.x x B, rows strided over the blocks) writes each block's min / max of the resized image b to
// part[b, block, 2]; `bl_mmnorm_*` (same grid shape) reduces those G partials and writes
// (v - lo) / max(hi - lo, tiny) of each resized value v, as torch's `(y - y.amin()) / (y.amax() - y.amin()).clamp_min()`
template <typename TI>
__device__ __forceinline__ void blmm_impl(const TI* __restrict__ x, float* __restrict__ part, int ih, int iw, int oh,
                                          int ow, float rh, float rw) {
    const TI* q = x + (long long)blockIdx.y * ih * iw;
    float lo = __int_as_float(0x7f800000), hi = -lo;
    for (int oy = blockIdx.x; oy < oh; oy += gridDim.x)
        for (int ox = threadIdx.x; ox < ow; ox += blockDim.x) {
            float v = bl_at(q, ih, iw, oh, ow, rh, rw, oy, ox);
            lo = nmin(lo, v);
            hi = nmax(hi, v);
        }
    block_minmax(lo, hi);
    if (threadIdx.x == 0) {
        float* pp = part + 2 * ((long long)blockIdx.y * gridDim.x + blockIdx.x);
        pp[0] = lo, pp[1] = hi;
    }
}

template <typename TI>
__device__ __forceinline__ void bl_mmnorm_impl(const TI* __restrict__ x, const float* __restrict__ part,
                                               float* __restrict__ y, int G, float tiny, int ih, int iw, int oh,
                                               int ow, float rh, float rw) {
    int b = blockIdx.y;
    const float* pp = part + 2LL * b * G;
    float lo = __int_as_float(0x7f800000), hi = -lo;
    for (int i = threadIdx.x; i < G; i += blockDim.x) lo = nmin(lo, pp[2 * i]), hi = nmax(hi, pp[2 * i + 1]);
    block_minmax(lo, hi);
    float d = __fsub_rn(hi, lo);
    d = d < tiny ? tiny : d;  // clamp_min: NaN stays NaN
    const TI* q = x + (long long)b * ih * iw;
    float* o = y + (long long)b * oh * ow;
    for (int oy = blockIdx.x; oy < oh; oy += gridDim.x)
        for (int ox = threadIdx.x; ox < ow; ox += blockDim.x)
            o[(long long)oy * ow + ox] = __fdiv_rn(__fsub_rn(bl_at(q, ih, iw, oh, ow, rh, rw, oy, ox), lo), d);
}

#define BLMM_ARGS(TI) const TI *x, float *part, int ih, int iw, int oh, int ow, float rh, float rw
#define BLMN_ARGS(TI) \
    const TI *x, const float *part, float *y, int G, float tiny, int ih, int iw, int oh, int ow, float rh, float rw
extern "C" __global__ void __launch_bounds__(256) blmm_h(BLMM_ARGS(__half)) {
    blmm_impl(x, part, ih, iw, oh, ow, rh, rw);
}
extern "C" __global__ void __launch_bounds__(256) blmm_f(BLMM_ARGS(float)) {
    blmm_impl(x, part, ih, iw, oh, ow, rh, rw);
}
extern "C" __global__ void __launch_bounds__(256) bl_mmnorm_h(BLMN_ARGS(__half)) {
    bl_mmnorm_impl(x, part, y, G, tiny, ih, iw, oh, ow, rh, rw);
}
extern "C" __global__ void __launch_bounds__(256) bl_mmnorm_f(BLMN_ARGS(float)) {
    bl_mmnorm_impl(x, part, y, G, tiny, ih, iw, oh, ow, rh, rw);
}

// isnet input: fp16 channels-last [B, oh, ow, 3] of (bilinear(x) - mean[c]) / std[c] (x float32 NCHW RGB; 32 x 8
// tiles, z = image: for this downscale faster than row-strided blocks, 1080 x 1920 -> 1024² 27.7 vs 33 us)
extern "C" __global__ void __launch_bounds__(256) bl_cl(const float* __restrict__ x, __half* __restrict__ y, int ih,
                                                        int iw, int oh, int ow, float rh, float rw, float m0, float m1,
                                                        float m2, float s0, float s1, float s2) {
    int ox = blockIdx.x * blockDim.x + threadIdx.x, oy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= ow || oy >= oh) return;
    long long plane = (long long)ih * iw;
    const float* q = x + 3 * plane * blockIdx.z;
    __half* o = y + ((long long)blockIdx.z * oh * ow + (long long)oy * ow + ox) * 3;
    o[0] = __float2half_rn(__fdiv_rn(__fsub_rn(bl_at(q, ih, iw, oh, ow, rh, rw, oy, ox), m0), s0));
    o[1] = __float2half_rn(__fdiv_rn(__fsub_rn(bl_at(q + plane, ih, iw, oh, ow, rh, rw, oy, ox), m1), s1));
    o[2] = __float2half_rn(__fdiv_rn(__fsub_rn(bl_at(q + 2 * plane, ih, iw, oh, ow, rh, rw, oy, ox), m2), s2));
}

// ---------------------------------------------------------------------------------------------------- antialias

// ATen's `BicubicFilterFunctor` (a = -0.5), written as ATen writes it so nvcc contracts it the same way
__device__ __forceinline__ float cubic(float x) {
    const float a = -0.5f;
    if (x < 0) x = -x;
    if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
    if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
    return 0;
}

// span (xmin, xsize) and normalised weights of output index i: ATen's `_compute_weights_span` / `_compute_weights`
// with the bilinear (triangle, `filt` 0) or bicubic (`filt` 1) filter. ATen's `center = scale * (i + 0.5)` (a double product, exact, rounded to float:
// compiled as a float multiply) is contracted into `center -+ support` and `xmin - center` (one fma each), the `+ 0.5`
// is added in double, and the fp16 weights are stored as half and divided by the half-rounded total (c10
// `Half /= float`).
extern "C" __global__ void aa_table(float* __restrict__ w, int2* __restrict__ span, int in, int out, float scale,
                                    int interp, int half, int filt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= out) return;
    float k = filt ? 2.0f : 1.0f;                     // interp_size * 0.5
    float support = scale >= 1.0f ? k * scale : k;  // (interp_size * 0.5) * scale in double: exact
    float ip = __fadd_rn((float)i, 0.5f);
    int xmin = max((int)((double)__fmaf_rn(scale, ip, -support) + 0.5), 0);
    int xsize = min((int)((double)__fmaf_rn(scale, ip, support) + 0.5), in) - xmin;
    float invscale = scale >= 1.0f ? (float)(1.0 / (double)scale) : 1.0f;
    float xmc = __fmaf_rn(-scale, ip, (float)xmin);
    float* wt = w + (long long)i * interp;
    float total = 0.f;
    for (int j = 0; j < xsize; ++j) {
        float t = __fmul_rn(__fadd_rn(__fadd_rn((float)j, xmc), 0.5f), invscale);
        float f;
        if (filt) {
            f = cubic(t);
        } else {
            t = t < 0.f ? -t : t;
            f = t < 1.f ? __fsub_rn(1.f, t) : 0.f;
        }
        wt[j] = half ? rnd<__half>(f) : f;
        total = __fadd_rn(total, f);
    }
    float den = half ? rnd<__half>(total) : total;
    for (int j = 0; j < xsize; ++j)
        if (total != 0.f) wt[j] = half ? rnd<__half>(__fdiv_rn(wt[j], den)) : __fdiv_rn(wt[j], den);
    for (int j = xsize; j < interp; ++j) wt[j] = 0.f;
    span[i] = make_int2(xmin, xsize);
}

// out[p] (oh x ow) of in[p] (ih x iw), planes p = b * C + c; with `part`, also each block's max of every image
// (part[b * blocks + block], blocks = gridDim.x * gridDim.y)
template <typename T>
__device__ __forceinline__ void aa_impl(const T* __restrict__ x, T* __restrict__ y, const float* __restrict__ wx,
                                        const int2* __restrict__ sx, const float* __restrict__ wy,
                                        const int2* __restrict__ sy, float* __restrict__ part, int B, int C, int ih,
                                        int iw, int oh, int ow, int nx, int ny) {
    int ox = blockIdx.x * blockDim.x + threadIdx.x, oy = blockIdx.y * blockDim.y + threadIdx.y;
    bool ok = ox < ow && oy < oh;
    int2 xs = make_int2(0, 0), ys = make_int2(0, 0);
    const float *wxp = wx, *wyp = wy;
    if (ok) {
        xs = sx[ox];
        ys = sy[oy];
        wxp = wx + (long long)ox * nx;
        wyp = wy + (long long)oy * ny;
    }
    long long in_plane = (long long)ih * iw, out_plane = (long long)oh * ow;
    int tid = threadIdx.y * blockDim.x + threadIdx.x, nt = blockDim.x * blockDim.y;
    __shared__ float red[32];
    for (int b = 0; b < B; ++b) {
        float m = __int_as_float(0xff800000);
        if (ok) {
            for (int c = 0; c < C; ++c) {
                long long p = (long long)b * C + c;
                const T* src = x + p * in_plane + (long long)ys.x * iw + xs.x;
                float acc = 0.f;
                for (int r = 0; r < ys.y; ++r) {
                    const T* q = src + (long long)r * iw;
                    float h = __fmul_rn(ld(q), wxp[0]);
#pragma unroll 4
                    for (int j = 1; j < xs.y; ++j) h = __fmaf_rn(ld(q + j), wxp[j], h);
                    h = rnd<T>(h);
                    acc = r == 0 ? __fmul_rn(h, wyp[0]) : __fmaf_rn(h, wyp[r], acc);  // float products, contracted
                }
                T o = cvt<T>(acc);
                y[p * out_plane + (long long)oy * ow + ox] = o;
                m = nmax(m, rnd<T>(acc));
            }
        }
        if (part) {  // block max of image b
            for (int o = 16; o; o >>= 1) m = nmax(m, __shfl_xor_sync(0xffffffffu, m, o));
            if ((tid & 31) == 0) red[tid >> 5] = m;
            __syncthreads();
            if (tid < 32) {
                m = tid < nt / 32 ? red[tid] : __int_as_float(0xff800000);
                for (int o = 16; o; o >>= 1) m = nmax(m, __shfl_xor_sync(0xffffffffu, m, o));
                if (tid == 0) part[(long long)b * gridDim.x * gridDim.y + blockIdx.y * gridDim.x + blockIdx.x] = m;
            }
            __syncthreads();
        }
    }
}

#define AA_ARGS(T)                                                                                                    \
    const T *x, T *y, const float *wx, const int2 *sx, const float *wy, const int2 *sy, float *part, int B, int C,    \
        int ih, int iw, int oh, int ow, int nx, int ny
#define AA_CALL(T) aa_impl<T>(x, y, wx, sx, wy, sy, part, B, C, ih, iw, oh, ow, nx, ny)
extern "C" __global__ void __launch_bounds__(256) aa_f(AA_ARGS(float)) { AA_CALL(float); }
extern "C" __global__ void __launch_bounds__(256) aa_h(AA_ARGS(__half)) { AA_CALL(__half); }

// u2net input: fp16 channels-last [B, H, W, 3] of ((x / max(m, tiny)) - mean[c]) / std[c] (x float32 NCHW, 3
// channels, m = max over the `blocks` partial maxima of the image)
extern "C" __global__ void __launch_bounds__(256) norm_cl(const float* __restrict__ x, const float* __restrict__ part,
                                                          __half* __restrict__ y, int hw, int blocks, float tiny,
                                                          float m0, float m1, float m2, float s0, float s1, float s2) {
    int b = blockIdx.y;
    const float* pp = part + (long long)b * blocks;
    float m = __int_as_float(0xff800000);
    for (int i = threadIdx.x; i < blocks; i += blockDim.x) m = nmax(m, pp[i]);
    __shared__ float red[32];
    for (int o = 16; o; o >>= 1) m = nmax(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    m = red[0];
    for (int i = 1; i < (int)(blockDim.x >> 5); ++i) m = nmax(m, red[i]);
    m = m < tiny ? tiny : m;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hw) return;
    const float* q = x + (long long)b * 3 * hw + i;
    __half* o = y + ((long long)b * hw + i) * 3;
    o[0] = __float2half_rn(__fdiv_rn(__fsub_rn(__fdiv_rn(q[0], m), m0), s0));
    o[1] = __float2half_rn(__fdiv_rn(__fsub_rn(__fdiv_rn(q[hw], m), m1), s1));
    o[2] = __float2half_rn(__fdiv_rn(__fsub_rn(__fdiv_rn(q[2 * hw], m), m2), s2));
}

// classification input (`resize_crop` + `scale`): the [top, top + oh) x [left, left + ow) window of the antialiased
// resize (tables of the full resize) of float32 RGB NCHW x, clamped to [0, 1] (flags & 1, torch.clamp: NaN kept),
// then times `mul` (flags & 2) or (v - mean[c]) / std[c] (flags & 4); float32 NCHW [B, 3, oh, ow], planes over z.
// With `t` (`aa_rows`: the x pass of input rows [r0, r0 + R) at the window's columns), only the y pass is left.
extern "C" __global__ void __launch_bounds__(256) aa_crop(const float* __restrict__ x, const float* __restrict__ t,
                                                          float* __restrict__ y, const float* __restrict__ wx,
                                                          const int2* __restrict__ sx, const float* __restrict__ wy,
                                                          const int2* __restrict__ sy, int ih, int iw, int oh, int ow,
                                                          int top, int left, int nx, int ny, int r0, int R, int flags,
                                                          float mul, float m0, float m1, float m2, float s0, float s1,
                                                          float s2) {
    int ox = blockIdx.x * blockDim.x + threadIdx.x, oy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= ow || oy >= oh) return;
    int2 ys = sy[oy + top];
    const float* wyp = wy + (long long)(oy + top) * ny;
    long long p = blockIdx.z;
    float acc = 0.f;
    if (t) {
        const float* q = t + (p * R + ys.x - r0) * ow + ox;
        for (int r = 0; r < ys.y; ++r) {
            float h = q[(long long)r * ow];
            acc = r == 0 ? __fmul_rn(h, wyp[0]) : __fmaf_rn(h, wyp[r], acc);
        }
    } else {
        int2 xs = sx[ox + left];
        const float* wxp = wx + (long long)(ox + left) * nx;
        const float* src = x + p * ih * iw + (long long)ys.x * iw + xs.x;
        for (int r = 0; r < ys.y; ++r) {
            const float* q = src + (long long)r * iw;
            float h = __fmul_rn(__ldg(q), wxp[0]);
            for (int j = 1; j < xs.y; ++j) h = __fmaf_rn(__ldg(q + j), wxp[j], h);
            acc = r == 0 ? __fmul_rn(h, wyp[0]) : __fmaf_rn(h, wyp[r], acc);
        }
    }
    int c = (int)(p % 3);
    if ((flags & 1) && acc == acc) acc = fminf(fmaxf(acc, 0.f), 1.f);
    if (flags & 2) acc = __fmul_rn(acc, mul);
    if (flags & 4) {
        float m = c == 0 ? m0 : c == 1 ? m1 : m2, sd = c == 0 ? s0 : c == 1 ? s1 : s2;
        acc = __fdiv_rn(__fsub_rn(acc, m), sd);
    }
    y[p * oh * ow + (long long)oy * ow + ox] = acc;
}

// the x pass of `aa_crop`: t[p, r, ox] = the span sum of input row r0 + r at output column left + ox (as ATen's row
// sums: first product, then fmas in tap order)
extern "C" __global__ void __launch_bounds__(256) aa_rows(const float* __restrict__ x, float* __restrict__ t,
                                                          const float* __restrict__ wx, const int2* __restrict__ sx,
                                                          int ih, int iw, int ow, int left, int nx, int r0, int R) {
    int ox = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= ow || r >= R) return;
    long long p = blockIdx.z;
    int2 xs = sx[ox + left];
    const float* wxp = wx + (long long)(ox + left) * nx;
    const float* q = x + (p * ih + r0 + r) * iw + xs.x;
    float h = __fmul_rn(__ldg(q), wxp[0]);
    for (int j = 1; j < xs.y; ++j) h = __fmaf_rn(__ldg(q + j), wxp[j], h);
    t[(p * R + r) * ow + ox] = h;
}

// Pillow's two fixed-point passes (bilinear / bicubic taps of `pil_resize.pil_passes`) in one launch from uint8 RGB
// levels: the RT-DETR family input. src: uint8 [B, 3, H, W]. Pass one along y if v1 (taps i1 / w1 per output row), else
// along x; its sums are clamped to 0..255 as Pillow's intermediate image; pass two along the other axis. Same integer
// sums as `detr_ops` prepare_pass1 / prepare_pass2. dst: channels-last [B, PH, PW, 3] half, written at [:OH, :OW]:
// mode 0 level / 255; mode 1 fma(half(level / 255), aff[c], aff[3 + c]) (DETR, as ATen addcmul); mode 2 level - aff[c]
// with the channels flipped to BGR (R-CNN).
// A block is a 32 x 32 output tile. Shared memory: the tile's tap tables ([tap][position]), the pass-one values at the
// pass-two source indices the tile reads (`span` bounds their count), the output tile (coalesced stores). Pass one
// gathers from global memory, a warp along the source row; each thread keeps 4 sums in flight in both passes.
extern "C" __global__ void __launch_bounds__(256) pil2_cl(const uint8_t* src, const long long* i1, const int* w1,
                                                          const long long* i2, const int* w2, __half* dst,
                                                          const float* aff, int h, int w, int oh, int ow, int t1,
                                                          int t2, int v1, int span, int mode, int ph, int pw) {
    extern __shared__ int tab[];  // ti1, tw1 [t1][32], ti2, tw2 [t2][32], pass-one values, output tile
    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 32 + tx, b = blockIdx.z;
    const int ox0 = blockIdx.x * 32, oy0 = blockIdx.y * 32;
    const int o1 = v1 ? oy0 : ox0, m1 = min(32, (v1 ? oh : ow) - o1);
    const int o2 = v1 ? ox0 : oy0, m2 = min(32, (v1 ? ow : oh) - o2);
    int *ti1 = tab, *tw1 = ti1 + 32 * t1, *ti2 = tw1 + 32 * t1, *tw2 = ti2 + 32 * t2;
    uint8_t* mid = (uint8_t*)(tw2 + 32 * t2);  // v1: [3][p][s], else [3][s][p] (p: pass-one position in the tile)
    __half* tile = (__half*)(mid + ((96 * span + 15) & ~15));  // [32][32 * 3]
    const int lo2 = (int)i2[(long long)o2 * t2], r2 = (int)i2[(long long)(o2 + m2) * t2 - 1] - lo2 + 1;
    for (int k = tid; k < m1 * t1; k += 256) {
        ti1[k % t1 * 32 + k / t1] = (int)i1[(long long)o1 * t1 + k];
        tw1[k % t1 * 32 + k / t1] = w1[(long long)o1 * t1 + k];
    }
    for (int k = tid; k < m2 * t2; k += 256) {
        ti2[k % t2 * 32 + k / t2] = (int)i2[(long long)o2 * t2 + k] - lo2;
        tw2[k % t2 * 32 + k / t2] = w2[(long long)o2 * t2 + k];
    }
    __syncthreads();
    const long long hw = (long long)h * w;
    const uint8_t* plane = src + b * 3 * hw;
    // pass one: v1 a warp per position (lanes along the source row), else a warp per source row (lanes: positions)
    const int na = v1 ? m1 : r2, nb = v1 ? r2 : m1;
    for (int a0 = ty; a0 < na; a0 += 32) {
        for (int bb = tx; bb < nb; bb += 32) {
            int m[4][3];
#pragma unroll
            for (int u = 0; u < 4; ++u) m[u][0] = m[u][1] = m[u][2] = 1 << 21;
#pragma unroll 2
            for (int j = 0; j < t1; ++j) {
#pragma unroll
                for (int u = 0; u < 4; ++u) {  // rows past the end repeat the last one: straight-line loads
                    const int a = min(a0 + 8 * u, na - 1), p = v1 ? a : bb, s = v1 ? bb : a;
                    const int q = ti1[j * 32 + p], wt = tw1[j * 32 + p];
                    const uint8_t* at = plane + (v1 ? (long long)q * w + lo2 + s : (long long)(lo2 + s) * w + q);
                    m[u][0] += (int)__ldg(at) * wt;
                    m[u][1] += (int)__ldg(at + hw) * wt;
                    m[u][2] += (int)__ldg(at + 2 * hw) * wt;
                }
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int a = a0 + 8 * u, p = v1 ? a : bb, s = v1 ? bb : a;
                if (a >= na) break;
#pragma unroll
                for (int ch = 0; ch < 3; ++ch)
                    mid[v1 ? (ch * 32 + p) * r2 + s : (ch * r2 + s) * 32 + p] = (uint8_t)min(255, max(0, m[u][ch] >> 22));
            }
        }
    }
    __syncthreads();
    // pass two: thread (tx, ty) the outputs (tx, ty + 8 i) of the tile
    int acc[4][3];
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = acc[i][2] = 1 << 21;
    for (int k = 0; k < t2; ++k) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {  // positions past the edge repeat the last one (not stored)
            const int p = min(v1 ? ty + 8 * i : tx, m1 - 1), q = min(v1 ? tx : ty + 8 * i, m2 - 1);
            const int s = ti2[k * 32 + q], wt = tw2[k * 32 + q];
#pragma unroll
            for (int ch = 0; ch < 3; ++ch) acc[i][ch] += (int)mid[v1 ? (ch * 32 + p) * r2 + s : (ch * r2 + s) * 32 + p] * wt;
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int ch = 0; ch < 3; ++ch)
        {
            const float l = (float)min(255, max(0, acc[i][ch] >> 22));
            const int c = mode == 2 ? 2 - ch : ch;  // mode 2: BGR
            float v = l / 255.f;
            if (mode == 1) v = __fmaf_rn(__half2float(__float2half(v)), __ldg(aff + c), __ldg(aff + 3 + c));  // ATen addcmul
            if (mode == 2) v = __fsub_rn(l, __ldg(aff + c));
            tile[((ty + 8 * i) * 32 + tx) * 3 + c] = __float2half(v);
        }
    __syncthreads();
    const int nx = min(32, ow - ox0) * 3;
    for (int y = ty; y < min(32, oh - oy0); y += 8) {
        __half* out = dst + (((long long)b * ph + oy0 + y) * pw + ox0) * 3;
        for (int x = tx; x < nx; x += 32) out[x] = tile[y * 96 + x];
    }
}
