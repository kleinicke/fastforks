// PyTorch's resizes: the same float32 operations in the same order as ATen CUDA (torch 2.14), so the outputs are
// bit-equal to F.interpolate's.
//
// bilinear (`upsample_bilinear2d_out_frame`): src = max(scale * (dst + 0.5) - 0.5, 0) with one fma, or scale * dst
// (align_corners); the second tap clamped at the border, the two rows with the low-index multiply-add contraction of
// ATen (fma(w0, a, w1 * b); NHWC, its float32 channels-last kernel: the first row's is fma(w1, b, w0 * a)). nearest:
// src = floor(dst * scale) or floor((dst + 0.5) * scale). bicubic (`cubic_*`, A = -0.75): 4 x 4 taps clamped at the
// border, along x, then y.
// `resize_norm_*` first map every tap v to (v - lo) / den (per image, `minmax_h`), i.e. resize a min-max normalised map
// without writing it.
// antialias (`upsample_gen2d_aa_out_frame`): per output index the filter span and its normalised weights (`aa_table`,
// as `_compute_weights`), then per pixel the rows of the span reduced along x (stored as the element type, as ATen's
// shared buffer), then along y; in one launch (`aa_*`) or the rows in one before (`aa_rows_*`). `aa_u`: from uint8.
// `avg_*`, `sum_*`: PyTorch's average pools with float32 sums.
#include <cuda_fp16.h>
#include <stdint.h>

template <typename T>
__device__ __forceinline__ float ld(const T* p);
template <>
__device__ __forceinline__ float ld<float>(const float* p) { return __ldg(p); }
template <>
__device__ __forceinline__ float ld<__half>(const __half* p) { return __half2float(__ldg(p)); }
template <>  // a uint8 image in [0, 1]: PyTorch's `x / 255` multiplies by the rounded 1 / 255
__device__ __forceinline__ float ld<uint8_t>(const uint8_t* p) { return __fmul_rn((float)__ldg(p), 1.f / 255.f); }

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

enum { ALIGN = 1, NEAREST = 2, EXACT = 4, NHWC = 8 };  // `mode` of the resizes (0: bilinear, align_corners=False)

// the source indices of output index o and their weights
__device__ __forceinline__ void taps(int o, int in, float r, int mode, int& i0, int& i1, float& l0, float& l1) {
    if (mode >= NEAREST) {
        i0 = i1 = min((int)floorf(__fmul_rn(mode == EXACT ? (float)o + 0.5f : (float)o, r)), in - 1);
        return;
    }
    float s = mode == ALIGN ? __fmul_rn(r, (float)o) : __fmaf_rn(r, (float)o + 0.5f, -0.5f);
    s = s < 0.f ? 0.f : s;
    i0 = (int)s;
    i1 = i0 + (i0 < in - 1 ? 1 : 0);
    l1 = __fsub_rn(s, (float)i0);
    l0 = __fsub_rn(1.f, l1);
}

// what one thread moves: 16 bytes of a channels-last map (8 halves, 4 floats), or one value
__device__ __forceinline__ void get(const uint4* p, float (&v)[8]) {
    const uint4 u = __ldg(p);
    const __half2* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(h[i]);
        v[2 * i] = f.x, v[2 * i + 1] = f.y;
    }
}
__device__ __forceinline__ void put(uint4* p, const float (&v)[8]) {
    uint4 u;
    __half2* h = reinterpret_cast<__half2*>(&u);
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = __floats2half2_rn(v[2 * i], v[2 * i + 1]);
    *p = u;
}
__device__ __forceinline__ void get(const float4* p, float (&v)[4]) {
    const float4 u = __ldg(p);
    v[0] = u.x, v[1] = u.y, v[2] = u.z, v[3] = u.w;
}
__device__ __forceinline__ void put(float4* p, const float (&v)[4]) { *p = make_float4(v[0], v[1], v[2], v[3]); }
template <typename T>
__device__ __forceinline__ void get(const T* p, float (&v)[1]) { v[0] = ld(p); }
template <typename T>
__device__ __forceinline__ void put(T* p, const float (&v)[1]) { *p = cvt<T>(v[0]); }

// Maps are `planes` of h x w pixels of `packs` Vs of N channels: a channels-last batch, or (one pack, N = 1) the planes
// of an NCHW one. A block's threads take the packs of neighbouring pixels of an output row (x), which `cols` blocks
// share, of every `groups`-th plane (y: several planes of short rows); an image-sized output is strided over the blocks
// (small blocks launched once are bound by their launches, 1024² -> 1080 x 1920: 62 -> 20 us).
// f(row, pack, first pixel, pixel step, first plane)
template <typename F>
__device__ __forceinline__ void rows(int oh, int packs, int cols, int groups, F f) {
    const int side = blockDim.x / packs, planes = blockDim.y;
    for (int j = blockIdx.x; j < oh * cols * (groups / planes); j += gridDim.x)
        f(j / cols % oh, threadIdx.x % packs, j % cols * side + threadIdx.x / packs, cols * side,
          j / cols / oh * planes + threadIdx.y);
}

// a thread's pixels of its row, in every plane it has; `setup` makes the x taps
template <typename S, typename F>
__device__ __forceinline__ void pixels(int ox, int ow, int step, int group, int planes, int groups, S setup, F pixel) {
    if (planes <= groups)  // its own loop: ptxas unrolls it (2 x)
        for (; ox < ow && group < planes; ox += step) setup(ox), pixel(ox, group);
    else
        for (; ox < ow; ox += step) {
            setup(ox);
            for (int p = group; p < planes; p += groups) pixel(ox, p);
        }
}

// `lx`, `ly`: the maps' pixel strides in Vs (more than `packs`: channel slices of wider maps, as when the resize writes
// into a concatenation); NORM: the taps are (v - lo) / den of their image of C planes
#define RESIZE_ARGS                                                                                                   \
    const float *lo_den, int C, int planes, int ih, int iw, int oh, int ow, int packs, int lx, int ly, int cols,      \
        int groups, float rh, float rw, int mode
template <int N, bool NORM, typename TI, typename TO>
__device__ __forceinline__ void resize_impl(const TI* __restrict__ x, TO* __restrict__ y, RESIZE_ARGS) {
    const bool nhwc = mode & NHWC;
    mode &= ~NHWC;
    const int plane = ih * iw * lx, out = oh * ow * ly;  // Vs of a plane: below 2^31, so 32-bit offsets in one
    rows(oh, packs, cols, groups, [&](int oy, int pack, int ox, int step, int group) {
        int h0, h1, w0, w1;
        float a0, a1, b0, b1;
        taps(oy, ih, rh, mode, h0, h1, a0, a1);
        const int r0 = h0 * iw * lx + pack, r1 = h1 * iw * lx + pack;
        auto pixel = [&](int ox, int p) {
            const TI* q = x + (long long)p * plane;
            TO* o = y + (long long)p * out + ((oy * ow + ox) * ly + pack);
            auto at = [&](int i, float(&v)[N]) {
                get(q + i, v);
                if (NORM) v[0] = __fdiv_rn(__fsub_rn(v[0], lo_den[2 * (p / C)]), lo_den[2 * (p / C) + 1]);
            };
            float a[N], b[N], c[N], d[N];
            at(r0 + (nhwc ? w1 : w0) * lx, a);  // ATen's: the first row's sum in the other order
            if (mode < NEAREST) {
                at(r0 + (nhwc ? w0 : w1) * lx, b);
                at(r1 + w0 * lx, c);
                at(r1 + w1 * lx, d);
#pragma unroll
                for (int i = 0; i < N; ++i)
                    a[i] = __fmaf_rn(a0, __fmaf_rn(nhwc ? b1 : b0, a[i], __fmul_rn(nhwc ? b0 : b1, b[i])),
                                     __fmul_rn(a1, __fmaf_rn(b0, c[i], __fmul_rn(b1, d[i]))));
            }
            put(o, a);
        };
        pixels(ox, ow, step, group, planes, groups, [&](int ox) { taps(ox, iw, rw, mode, w0, w1, b0, b1); }, pixel);
    });
}

#define RESIZE(name, TI, TO, N, NORM)                                                                                 \
    extern "C" __global__ void __launch_bounds__(256) name(const TI* x, TO* y, RESIZE_ARGS) {                         \
        resize_impl<N, NORM>(x, y, lo_den, C, planes, ih, iw, oh, ow, packs, lx, ly, cols, groups, rh, rw, mode);     \
    }
RESIZE(resize_h8, uint4, uint4, 8, false)
RESIZE(resize_f4, float4, float4, 4, false)
RESIZE(resize_h, __half, __half, 1, false)
RESIZE(resize_f, float, float, 1, false)
RESIZE(resize_norm_h, __half, float, 1, true)
RESIZE(resize_norm_f, float, float, 1, true)

// ATen's cubic weights (`get_cubic_upsampling_coefficients`) of output index o, the first of its 4 inputs is i0
__device__ __forceinline__ void cubic(int o, float r, int mode, int& i0, float (&c)[4]) {
    const float A = -0.75f, s = mode & ALIGN ? __fmul_rn(r, (float)o) : __fmaf_rn(r, (float)o + 0.5f, -0.5f);
    const float f = floorf(s), t = s - f, u = 1.f - t;
    auto near = [&](float x) { return ((A + 2) * x - (A + 3)) * x * x + 1; };
    auto far = [&](float x) { return ((A * x - 5 * A) * x + 8 * A) * x - 4 * A; };
    i0 = (int)f - 1;
    c[0] = far(t + 1.f), c[1] = near(t), c[2] = near(u), c[3] = far(u + 1.f);
}

template <int N, typename V>
__device__ __forceinline__ void cubic_impl(const V* __restrict__ x, V* __restrict__ y, RESIZE_ARGS) {
    const int plane = ih * iw * lx, out = oh * ow * ly;
    rows(oh, packs, cols, groups, [&](int oy, int pack, int ox, int step, int group) {
        int y0, x0;
        float cy[4], cx[4];
        cubic(oy, rh, mode, y0, cy);
        auto pixel = [&](int ox, int p) {
            const V* q = x + (long long)p * plane + pack;
            float v[4][N], s[4][N];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int row = min(max(y0 + k, 0), ih - 1) * iw;
#pragma unroll
                for (int j = 0; j < 4; ++j) get(q + (row + min(max(x0 + j, 0), iw - 1)) * lx, v[j]);
#pragma unroll
                for (int i = 0; i < N; ++i)
                    s[k][i] = v[0][i] * cx[0] + v[1][i] * cx[1] + v[2][i] * cx[2] + v[3][i] * cx[3];
            }
#pragma unroll
            for (int i = 0; i < N; ++i)
                s[0][i] = s[0][i] * cy[0] + s[1][i] * cy[1] + s[2][i] * cy[2] + s[3][i] * cy[3];
            put(y + (long long)p * out + ((oy * ow + ox) * ly + pack), s[0]);
        };
        pixels(ox, ow, step, group, planes, groups, [&](int ox) { cubic(ox, rw, mode, x0, cx); }, pixel);
    });
}

#define CUBIC(name, V, N)                                                                                             \
    extern "C" __global__ void __launch_bounds__(256) name(const V* x, V* y, RESIZE_ARGS) {                           \
        cubic_impl<N>(x, y, lo_den, C, planes, ih, iw, oh, ow, packs, lx, ly, cols, groups, rh, rw, mode);            \
    }
CUBIC(cubic_h8, uint4, 8)
CUBIC(cubic_f4, float4, 4)
CUBIC(cubic_h, __half, 1)
CUBIC(cubic_f, float, 1)

// the inputs [a, b) of output p: AvgPool2d's (kernel k, stride s) or, k = 0, AdaptiveAvgPool2d's
__device__ __forceinline__ void window(int p, int in, int out, int k, int s, int pad, int& a, int& b) {
    a = k ? max(p * s - pad, 0) : (int)((long long)p * in / out);
    b = k ? min(p * s - pad + k, in) : (int)(((long long)(p + 1) * in + out - 1) / out);
}

#define POOL_ARGS                                                                                                     \
    int planes, int h, int w, int packs, int P, int Q, int cols, int groups, int kh, int kw, int sh, int sw, int ph,  \
        int pw, int area
#define POOL_PASS planes, h, w, packs, P, Q, cols, groups, kh, kw, sh, sw, ph, pw, area

// average pools to P x Q (`area`: the divisor, 0: each window's inputs), small windows: a thread sums one, in ATen's
// order
template <int N, typename V>
__device__ __forceinline__ void avg_impl(const V* __restrict__ x, V* __restrict__ y, POOL_ARGS) {
    const int plane = h * w * packs, out = P * Q * packs;
    rows(P, packs, cols, groups, [&](int oy, int pack, int ox, int step, int group) {
        int y0, y1, x0, x1;
        window(oy, h, P, kh, sh, ph, y0, y1);
        const V* q = x + (long long)group * plane + (y0 * w * packs + pack);
        V* o = y + (long long)group * out + (oy * Q * packs + pack);
        for (; ox < Q; ox += step) {
            window(ox, w, Q, kw, sw, pw, x0, x1);
            const float n = (float)(area ? area : (y1 - y0) * (x1 - x0));
            const V* row0 = q + x0 * packs;
            V* po = o + ox * packs;
            for (int p = group; p < planes; p += groups) {
                float s[N], v[N];
#pragma unroll
                for (int i = 0; i < N; ++i) s[i] = 0.f;
                const V* row = row0;
                for (int r = y0; r < y1; ++r, row += w * packs)
                    for (int c = 0; c < x1 - x0; ++c) {
                        get(row + c * packs, v);
#pragma unroll
                        for (int i = 0; i < N; ++i) s[i] += v[i];
                    }
#pragma unroll
                for (int i = 0; i < N; ++i) s[i] = __fdiv_rn(s[i], n);
                put(po, s);
                row0 += (long long)groups * plane, po += (long long)groups * out;
            }
        }
    });
}

// few large windows: a warp sums one, a block has those of blockDim.y neighbouring packs
template <int N, typename V>
__device__ __forceinline__ void sum_impl(const V* __restrict__ x, V* __restrict__ y, POOL_ARGS) {
    const int pack = blockIdx.x * blockDim.y + threadIdx.y;
    if (pack >= packs) return;
    int y0, y1, x0, x1;
    window(blockIdx.y / Q, h, P, kh, sh, ph, y0, y1);
    window(blockIdx.y % Q, w, Q, kw, sw, pw, x0, x1);
    const int k = x1 - x0, dr = 32 / k, dc = 32 % k;
    float s[N], v[4][N];
#pragma unroll
    for (int i = 0; i < N; ++i) s[i] = 0.f;
    const V* in = x + (long long)blockIdx.z * (h * w * packs) + pack;
    for (int r = y0 + threadIdx.x / k, c = x0 + threadIdx.x % k; r < y1;) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {  // 4 loads in flight
#pragma unroll
            for (int i = 0; i < N; ++i) v[u][i] = 0.f;
            if (r < y1) get(in + (r * w + c) * packs, v[u]);
            r += dr, c += dc;
            if (c >= x1) c -= k, ++r;
        }
#pragma unroll
        for (int u = 0; u < 4; ++u)
#pragma unroll
            for (int i = 0; i < N; ++i) s[i] += v[u][i];
    }
#pragma unroll
    for (int i = 0; i < N; ++i)
        for (int o = 16; o; o >>= 1) s[i] += __shfl_xor_sync(0xffffffffu, s[i], o);
    if (threadIdx.x) return;
    const float n = (float)(area ? area : (y1 - y0) * k);
#pragma unroll
    for (int i = 0; i < N; ++i) s[i] = __fdiv_rn(s[i], n);
    put(y + ((long long)blockIdx.z * P * Q + blockIdx.y) * packs + pack, s);
}

#define POOLS(s, V, N)                                                                                                \
    extern "C" __global__ void __launch_bounds__(256) avg_##s(const V* x, V* y, POOL_ARGS) {                          \
        avg_impl<N>(x, y, POOL_PASS);                                                                                 \
    }                                                                                                                 \
    extern "C" __global__ void __launch_bounds__(256) sum_##s(const V* x, V* y, POOL_ARGS) {                          \
        sum_impl<N>(x, y, POOL_PASS);                                                                                 \
    }
POOLS(h8, uint4, 8)
POOLS(f4, float4, 4)
POOLS(h, __half, 1)
POOLS(f, float, 1)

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

// float32 bilinear output (oy, ox) of one plane q (ih x iw), as `resize_f` of q converted to float
template <typename TI>
__device__ __forceinline__ float bl_at(const TI* __restrict__ q, int ih, int iw, int oh, int ow, float rh, float rw,
                                       int oy, int ox) {
    if (ih == oh && iw == ow) return ld(q + (long long)oy * iw + ox);
    int h0, h1, w0, w1;
    float a0, a1, b0, b1;
    taps(oy, ih, rh, 0, h0, h1, a0, a1);
    taps(ox, iw, rw, 0, w0, w1, b0, b1);
    const TI *r0 = q + (long long)h0 * iw, *r1 = q + (long long)h1 * iw;
    return __fmaf_rn(a0, __fmaf_rn(b0, ld(r0 + w0), __fmul_rn(b1, ld(r0 + w1))),
                     __fmul_rn(a1, __fmaf_rn(b0, ld(r1 + w0), __fmul_rn(b1, ld(r1 + w1)))));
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
// with the bilinear (triangle, `filt` 0) or bicubic (`filt` 1) filter. ATen's `center = scale * (i + 0.5)` (a double
// product, exact, rounded to float: compiled as a float multiply) is contracted into `center -+ support` and
// `xmin - center` (one fma each), the `+ 0.5` is added in double, and the fp16 weights are stored as half and divided by
// the half-rounded total (c10 `Half /= float`).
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

// the [top, top + oh) x [left, left + ow) window of the antialiased resize (tables of the full resize) of every plane
// of x (over z), then its value map: clamped to [0, 1] (flags & 1, torch.clamp: NaN kept), times `mul` (flags & 2),
// (v - mean[c]) / std[c] (flags & 4, RGB). With `t` (`aa_rows_*`: the x pass of input rows [r0, r0 + R) at the
// window's columns), only the y pass is left. `part`: each block's maximum, [plane][block]. S: float, half or uint8
// (0..255 for [0, 1])
template <typename S, typename T>
__device__ __forceinline__ void aa_impl(const S* __restrict__ x, const T* __restrict__ t, T* __restrict__ y,
                                        const float* __restrict__ wx, const int2* __restrict__ sx,
                                        const float* __restrict__ wy, const int2* __restrict__ sy,
                                        float* __restrict__ part, int ih, int iw, int oh, int ow, int top, int left,
                                        int nx, int ny, int r0, int R, int flags, float mul, float m0, float m1,
                                        float m2, float s0, float s1, float s2) {
    const int ox = blockIdx.x * blockDim.x + threadIdx.x, oy = blockIdx.y * blockDim.y + threadIdx.y;
    const long long p = blockIdx.z;
    float lo = 0.f, hi = __int_as_float(0xff800000);
    if (ox < ow && oy < oh) {
        const int2 ys = sy[oy + top];
        const float* wyp = wy + (long long)(oy + top) * ny;
        float acc = 0.f;
        if (t) {
            const T* q = t + (p * R + ys.x - r0) * ow + ox;
            for (int r = 0; r < ys.y; ++r) {
                const float h = ld(q + (long long)r * ow);
                acc = r == 0 ? __fmul_rn(h, wyp[0]) : __fmaf_rn(h, wyp[r], acc);
            }
        } else {
            const int2 xs = sx[ox + left];
            const float* wxp = wx + (long long)(ox + left) * nx;
            const S* q = x + (p * ih + ys.x) * iw + xs.x;
            for (int r = 0; r < ys.y; ++r, q += iw) {
                float h = __fmul_rn(ld(q), wxp[0]);
                for (int j = 1; j < xs.y; ++j) h = __fmaf_rn(ld(q + j), wxp[j], h);
                h = rnd<T>(h);
                acc = r == 0 ? __fmul_rn(h, wyp[0]) : __fmaf_rn(h, wyp[r], acc);  // float products, contracted
            }
        }
        if (flags) acc = rnd<T>(acc);
        if ((flags & 1) && acc == acc) acc = fminf(fmaxf(acc, 0.f), 1.f);
        if (flags & 2) acc = __fmul_rn(acc, mul);
        if (flags & 4) {
            const int c = (int)(p % 3);
            const float m = c == 0 ? m0 : c == 1 ? m1 : m2, sd = c == 0 ? s0 : c == 1 ? s1 : s2;
            acc = __fdiv_rn(__fsub_rn(acc, m), sd);
        }
        y[(p * oh + oy) * ow + ox] = cvt<T>(acc);
        hi = rnd<T>(acc);
    }
    if (!part) return;
    block_minmax(lo, hi);
    if (threadIdx.x == 0 && threadIdx.y == 0)
        part[(p * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x] = hi;
}

// the x pass of `aa_impl`: t[p, r, ox] = the span sum of input row r0 + r at output column left + ox (as ATen's row
// sums: first product, then fmas in tap order)
template <typename S, typename T>
__device__ __forceinline__ void aa_rows_impl(const S* __restrict__ x, T* __restrict__ t, const float* __restrict__ wx,
                                             const int2* __restrict__ sx, int ih, int iw, int ow, int left, int nx,
                                             int r0, int R) {
    const int ox = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= ow || r >= R) return;
    const long long p = blockIdx.z;
    const int2 xs = sx[ox + left];
    const float* wxp = wx + (long long)(ox + left) * nx;
    const S* q = x + (p * ih + r0 + r) * iw + xs.x;
    float h = __fmul_rn(ld(q), wxp[0]);
    for (int j = 1; j < xs.y; ++j) h = __fmaf_rn(ld(q + j), wxp[j], h);
    t[(p * R + r) * ow + ox] = cvt<T>(h);
}

#define AA_KERNELS(s, S, T)                                                                                           \
    extern "C" __global__ void __launch_bounds__(256) aa_##s(                                                         \
        const S* x, const T* t, T* y, const float* wx, const int2* sx, const float* wy, const int2* sy, float* part,  \
        int ih, int iw, int oh, int ow, int top, int left, int nx, int ny, int r0, int R, int flags, float mul,       \
        float m0, float m1, float m2, float s0, float s1, float s2) {                                                 \
        aa_impl(x, t, y, wx, sx, wy, sy, part, ih, iw, oh, ow, top, left, nx, ny, r0, R, flags, mul, m0, m1, m2, s0,  \
                s1, s2);                                                                                              \
    }                                                                                                                 \
    extern "C" __global__ void __launch_bounds__(256) aa_rows_##s(const S* x, T* t, const float* wx, const int2* sx,  \
                                                                  int ih, int iw, int ow, int left, int nx, int r0,   \
                                                                  int R) {                                            \
        aa_rows_impl(x, t, wx, sx, ih, iw, ow, left, nx, r0, R);                                                      \
    }
AA_KERNELS(f, float, float)
AA_KERNELS(h, __half, __half)
AA_KERNELS(u, uint8_t, float)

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
