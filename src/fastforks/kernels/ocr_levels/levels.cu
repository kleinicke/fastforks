#include <stdint.h>

extern "C" __global__ void bgr_bytes(const float* src, uint8_t* dst, int64_t plane, int64_t count) {
    for (int64_t i = int64_t(blockIdx.x)*blockDim.x+threadIdx.x; i < count; i += int64_t(blockDim.x)*gridDim.x) {
        const int channel = (i / plane) % 3;
        dst[i] = uint8_t(fminf(255.f, fmaxf(0.f, nearbyintf(src[i + (2 - 2*channel)*plane] * 255.f))));
    }
}

// Depthwise KxK convolution (stride 1, zero pad K / 2, groups == channels) on NCHW fp16 maps, float32 accumulation.
// Block: one plane (n, c), an output tile of TH x 64 (TH = 8 * 4 rows), the input tile + halo and the K x K weights in
// shared memory; each thread computes 8 vertically adjacent outputs of one column (each input row read once per thread).
// PyTorch's generic depthwise kernel runs PP-OCRv6's 9x9 layers at ~0.5 TMAC/s; this one at the float32 FMA rate.
#include <cuda_fp16.h>
template <int K>
__device__ __forceinline__ void dw_nchw(const __half* __restrict__ x, const __half* __restrict__ w,
                                        const __half* __restrict__ bias, __half* __restrict__ out, int C, int H, int W) {
    constexpr int TW = 64, RT = 8, TH = 4 * RT, P = K / 2, IW = TW + K - 1, IH = TH + K - 1;
    __shared__ float tile[IH][IW + 1];
    __shared__ float wk[K * K];
    const int plane = blockIdx.z, c = plane % C;
    const int x0 = blockIdx.x * TW, y0 = blockIdx.y * TH;
    const __half* src = x + (long long)plane * H * W;
    for (int i = threadIdx.x; i < K * K; i += blockDim.x) wk[i] = __half2float(w[c * K * K + i]);
    for (int i = threadIdx.x; i < IH * IW; i += blockDim.x) {
        const int r = i / IW, q = i % IW, gy = y0 + r - P, gx = x0 + q - P;
        tile[r][q] = (gy >= 0 && gy < H && gx >= 0 && gx < W) ? __half2float(src[(long long)gy * W + gx]) : 0.f;
    }
    __syncthreads();
    const int tx = threadIdx.x % TW, ty = (threadIdx.x / TW) * RT;
    float wr[K * K];
#pragma unroll
    for (int i = 0; i < K * K; ++i) wr[i] = wk[i];
    float acc[RT];
    const float b = bias ? __half2float(bias[c]) : 0.f;
#pragma unroll
    for (int r = 0; r < RT; ++r) acc[r] = b;
#pragma unroll
    for (int ir = 0; ir < RT + K - 1; ++ir) {
        float v[K];
#pragma unroll
        for (int j = 0; j < K; ++j) v[j] = tile[ty + ir][tx + j];
#pragma unroll
        for (int r = 0; r < RT; ++r) {
            const int i = ir - r;
            if (i >= 0 && i < K) {
#pragma unroll
                for (int j = 0; j < K; ++j) acc[r] = fmaf(v[j], wr[i * K + j], acc[r]);
            }
        }
    }
    const int gx = x0 + tx;
    if (gx >= W) return;
    __half* dst = out + (long long)plane * H * W;
#pragma unroll
    for (int r = 0; r < RT; ++r) {
        const int gy = y0 + ty + r;
        if (gy < H) dst[(long long)gy * W + gx] = __float2half_rn(acc[r]);
    }
}
extern "C" __global__ void __launch_bounds__(256) dw_nchw_k9(const __half* x, const __half* w, const __half* bias,
                                                             __half* out, int C, int H, int W) {
    dw_nchw<9>(x, w, bias, out, C, H, W);
}

// Epilogue of a 1x1 convolution run as a matmul on NCHW fp16 maps: out = act(y + bias[c]) with act none / relu / exact
// GELU / + residual. The sum is rounded to fp16 before the activation, so the result equals PyTorch's separate add and
// activation bit for bit; one read and one write instead of PyTorch's broadcast add (not vectorised) plus the activation.
template <int MODE>
__device__ __forceinline__ float epilogue(float t, float r) {
    if (MODE == 1) return t < 0.f ? 0.f : t;
    if (MODE == 2) return t * 0.5f * (1.f + erff(t * 0.70710678118654752440f));
    if (MODE == 3) return t + r;
    return t;
}
template <int MODE>
__device__ __forceinline__ __half bias_act1(__half y, float b, __half r) {
    const float t = __half2float(__float2half_rn(__half2float(y) + b));
    return __float2half_rn(epilogue<MODE>(t, MODE == 3 ? __half2float(r) : 0.f));
}
template <int MODE>
__device__ __forceinline__ void bias_act(const __half* __restrict__ y, const __half* __restrict__ bias,
                                         const __half* __restrict__ res, __half* __restrict__ out, int C, int HW,
                                         int planes) {
    const int stride = gridDim.x * blockDim.x;
    for (int p = blockIdx.y; p < planes; p += gridDim.y) {
        const float b = __half2float(bias[p % C]);
        const long long base = (long long)p * HW;
        if ((HW & 7) == 0) {
            const uint4* yv = reinterpret_cast<const uint4*>(y + base);
            const uint4* rv = reinterpret_cast<const uint4*>(MODE == 3 ? res + base : y + base);
            uint4* ov = reinterpret_cast<uint4*>(out + base);
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (HW >> 3); i += stride) {
                uint4 v = yv[i];
                uint4 r = MODE == 3 ? rv[i] : v;
                __half* hv = reinterpret_cast<__half*>(&v);
                const __half* hr = reinterpret_cast<const __half*>(&r);
#pragma unroll
                for (int k = 0; k < 8; ++k) hv[k] = bias_act1<MODE>(hv[k], b, hr[k]);
                ov[i] = v;
            }
        } else {
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < HW; i += stride)
                out[base + i] = bias_act1<MODE>(y[base + i], b, MODE == 3 ? res[base + i] : y[base + i]);
        }
    }
}
extern "C" __global__ void __launch_bounds__(256) bias_none(const __half* y, const __half* bias, const __half* res,
                                                            __half* out, int C, int HW, int planes) {
    bias_act<0>(y, bias, res, out, C, HW, planes);
}
extern "C" __global__ void __launch_bounds__(256) bias_relu(const __half* y, const __half* bias, const __half* res,
                                                            __half* out, int C, int HW, int planes) {
    bias_act<1>(y, bias, res, out, C, HW, planes);
}
extern "C" __global__ void __launch_bounds__(256) bias_gelu(const __half* y, const __half* bias, const __half* res,
                                                            __half* out, int C, int HW, int planes) {
    bias_act<2>(y, bias, res, out, C, HW, planes);
}
extern "C" __global__ void __launch_bounds__(256) bias_residual(const __half* y, const __half* bias, const __half* res,
                                                            __half* out, int C, int HW, int planes) {
    bias_act<3>(y, bias, res, out, C, HW, planes);
}

// Text-line crops as OpenCV warpPerspective (INTER_CUBIC, BORDER_REPLICATE) cuts them, bit-exact, all crops in one
// launch: per crop pixel the float64 coordinate sums of WarpPerspectiveInvoker (block rows of `bw` pixels, no FMA
// contraction: the same roundings as `fastforks.ocr._crop._coords`), 1/32-pixel fractions, the int16 bicubic table and
// the fixed-point sum of remapBicubic. meta per crop: (h, w, bw, first output pixel); out `[C, total]` concatenated.
extern "C" __global__ void __launch_bounds__(256) warp_crops(const uint8_t* __restrict__ img, const double* __restrict__ mats,
                                                             const int* __restrict__ meta, const short* __restrict__ tab,
                                                             uint8_t* __restrict__ out, int C, int H, int W, int total) {
    const int n = blockIdx.y;
    const int h = meta[4 * n], w = meta[4 * n + 1], bw = meta[4 * n + 2], first = meta[4 * n + 3];
    const double* m = mats + 9 * n;
    const double r0 = m[0], r1 = m[1], r2 = m[2], r3 = m[3], r4 = m[4], r5 = m[5], r6 = m[6], r7 = m[7], r8 = m[8];
    const long long plane = (long long)H * W;
    for (int pos = blockIdx.x * blockDim.x + threadIdx.x; pos < h * w; pos += gridDim.x * blockDim.x) {
        const int row = pos / w, col = pos % w;
        const double start = (double)(col / bw * bw), x1 = (double)(col % bw), y = (double)row;
        const double x0 = __dadd_rn(__dadd_rn(__dmul_rn(r0, start), __dmul_rn(r1, y)), r2);
        const double y0 = __dadd_rn(__dadd_rn(__dmul_rn(r3, start), __dmul_rn(r4, y)), r5);
        double ww = __dadd_rn(__dadd_rn(__dadd_rn(__dmul_rn(r6, start), __dmul_rn(r7, y)), r8), __dmul_rn(r6, x1));
        ww = ww != 0.0 ? __ddiv_rn(32.0, ww) : 0.0;
        const double lim = 2147483647.0;
        const double fx = __dmul_rn(__dadd_rn(x0, __dmul_rn(r0, x1)), ww);
        const double fy = __dmul_rn(__dadd_rn(y0, __dmul_rn(r3, x1)), ww);
        const long long ix = (long long)rint(fmin(fmax(fx, -lim - 1.0), lim));
        const long long iy = (long long)rint(fmin(fmax(fy, -lim - 1.0), lim));
        const int alpha = (int)((iy & 31) * 32 + (ix & 31));
        const int sx = (int)max(min(ix >> 5, 32767LL), -32768LL), sy = (int)max(min(iy >> 5, 32767LL), -32768LL);
        const short* t = tab + 16 * alpha;
        int xs[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) xs[k] = min(max(sx + k - 1, 0), W - 1);
        for (int c = 0; c < C; ++c) {
            const uint8_t* p = img + c * plane;
            int acc = 0;
#pragma unroll
            for (int k1 = 0; k1 < 4; ++k1) {
                const uint8_t* r = p + (long long)min(max(sy + k1 - 1, 0), H - 1) * W;
#pragma unroll
                for (int k2 = 0; k2 < 4; ++k2) acc += int(r[xs[k2]]) * int(t[k1 * 4 + k2]);
            }
            out[(long long)c * total + first + pos] = (uint8_t)min(max((acc + 16384) >> 15, 0), 255);
        }
    }
}

// 8-connected components of a [h, w] bool map by lock-free union-find (Komura 2015, Playne-Hawick 2018): rows are
// split into runs (each pixel's parent is its run's first pixel), then one union per contact of a run with a run in
// the row above links the larger root to the smaller one (atomicMin). Each component's root is so its smallest pixel
// index, the fixed point of `fastforks.ocr._runner.components`' min-label passes, in three launches, no host syncs.
__device__ __forceinline__ int cc_find(const int* parent, int a) {
    int p = __ldcg(parent + a);
    while (p != a) {
        a = p;
        p = __ldcg(parent + a);
    }
    return a;
}

__device__ __forceinline__ void cc_union(int* parent, int a, int b) {
    for (;;) {
        a = cc_find(parent, a);
        b = cc_find(parent, b);
        if (a == b) return;
        if (a > b) { const int t = a; a = b; b = t; }  // link root b (larger) under a
        const int old = atomicMin(parent + b, a);
        if (old == b) return;
        b = old;  // b was relinked meanwhile: retry from its new parent
    }
}

// one warp per row, 32 pixels per step: each set pixel's parent is the first pixel of its run (unset pixels: unused)
extern "C" __global__ void __launch_bounds__(256) cc_runs(const bool* __restrict__ mask, int* __restrict__ parent, int h,
                                                          int w) {
    const int lane = threadIdx.x & 31, y = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (y >= h) return;
    const bool* row = mask + (long long)y * w;
    int* out = parent + (long long)y * w;
    int carry = 0;
    for (int x0 = 0; x0 < w; x0 += 32) {
        const int x = x0 + lane;
        const bool m = x < w && row[x];
        const unsigned starts = __ballot_sync(0xffffffffu, m && (x == 0 || !row[x - 1]));
        const unsigned upto = starts & (0xffffffffu >> (31 - lane));
        if (m) out[x] = upto ? y * w + x0 + 31 - __clz(upto) : carry;
        if (starts) carry = y * w + x0 + 31 - __clz(starts);
    }
}

// one union per (run, run above) contact: a run start takes the run above it or above-left, every other contact is
// the start of an upper run at the up-right of a run pixel (the other neighbours are covered by the pixel to the left)
extern "C" __global__ void __launch_bounds__(256) cc_merge8(const bool* __restrict__ mask, int* parent, int h, int w) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x + w; i < h * w; i += gridDim.x * blockDim.x) {
        if (!mask[i]) continue;
        const int x = i % w, u = i - w;
        if (x == 0 || !mask[i - 1]) {
            if (mask[u]) cc_union(parent, i, u);
            else if (x > 0 && mask[u - 1]) cc_union(parent, i, u - 1);
        }
        if (x + 1 < w && mask[u + 1] && !mask[u]) cc_union(parent, i, u + 1);
    }
}

extern "C" __global__ void __launch_bounds__(256) cc_flatten(const bool* __restrict__ mask, const int* parent,
                                                             long long* __restrict__ label, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        label[i] = mask[i] ? (long long)cc_find(parent, i) : (long long)n;
}

// OpenCV INTER_LINEAR taps of output index d (`fastforks.detection._cv2_host.taps`): source position in double, then
// float32, 11-bit weights rounded to nearest even; columns outside the image take the border pixel with weight one.
__device__ __forceinline__ void lin_taps(int n_in, int n_out, int d, bool rows, int& i0, int& i1, int& w0, int& w1) {
    const double scale = __ddiv_rn((double)n_in, (double)n_out);
    float f = (float)__dadd_rn(__dmul_rn((double)d + 0.5, scale), -0.5);
    int s = (int)floorf(f);
    f = __fsub_rn(f, (float)s);
    if (!rows && (s < 0 || s >= n_in - 1)) {
        f = 0.f;
        s = s < 0 ? 0 : n_in - 1;
    }
    w0 = __float2int_rn(__fmul_rn(__fsub_rn(1.f, f), 2048.f));
    w1 = __float2int_rn(__fmul_rn(f, 2048.f));
    i0 = min(max(s, 0), n_in - 1);
    i1 = min(max(s + 1, 0), n_in - 1);
}

// The recogniser batch of `fastforks.ocr._runner.rec_batches` in one launch: blockIdx.y = line, each line (uint8
// [3, h, w], any strides) resized to height 48 x its width with OpenCV's linear resize (8-bit fixed point; identity
// and the exact 2x shrink as OpenCV), then `(x / 255 - 0.5) / 0.5` in float32 as PyTorch CUDA; zeros right of the line.
// meta per line (int64): data pointer, channel / row / column strides, h, w, resized width. Stored as T, NCHW or
// NHWC (the channels-last recogniser's layout; fp16 = PyTorch's `.to(half)` of the float32 value).
template <typename T, bool NHWC>
__device__ __forceinline__ void rec_lines(const long long* __restrict__ meta, T* __restrict__ out, int width) {
    // one thread per output column x of line blockIdx.y: its column taps once, the 48 row taps once per block
    const long long* m = meta + 7 * blockIdx.y;
    const unsigned char* src = reinterpret_cast<const unsigned char*>(m[0]);
    const long long cs = m[1], ys = m[2], xs = m[3];
    const int h = (int)m[4], w = (int)m[5], rw = (int)m[6];
    const bool same = h == 48 && w == rw, half = h == 96 && w == 2 * rw;
    __shared__ int ry0[48], ry1[48], rb0[48], rb1[48];
    if (!same && !half && threadIdx.x < 48) {
        int y0, y1, b0, b1;
        lin_taps(h, 48, threadIdx.x, true, y0, y1, b0, b1);
        ry0[threadIdx.x] = y0, ry1[threadIdx.x] = y1, rb0[threadIdx.x] = b0, rb1[threadIdx.x] = b1;
    }
    __syncthreads();
    T* o = out + (long long)blockIdx.y * 3 * 48 * width;
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width) return;
    const auto at = [&](int c, int y) -> T& { return NHWC ? o[(y * width + x) * 3 + c] : o[(c * 48 + y) * width + x]; };
    if (x >= rw) {
        for (int c = 0; c < 3; ++c)
            for (int y = 0; y < 48; ++y) at(c, y) = T(0.f);
        return;
    }
    int x0 = 0, x1 = 0, a0 = 0, a1 = 0;
    if (!same && !half) lin_taps(w, rw, x, false, x0, x1, a0, a1);
    for (int c = 0; c < 3; ++c) {
        const unsigned char* p = src + c * cs;
        for (int y = 0; y < 48; ++y) {
            int level;
            if (same) {
                level = p[y * ys + x * xs];
            } else if (half) {
                const unsigned char* q = p + 2 * y * ys + 2 * x * xs;
                level = (q[0] + q[xs] + q[ys] + q[ys + xs] + 2) >> 2;
            } else {
                const unsigned char *r0 = p + ry0[y] * ys, *r1 = p + ry1[y] * ys;
                const int t0 = (((r0[x0 * xs] * a0 + r0[x1 * xs] * a1) >> 4) * rb0[y]) >> 16;
                const int t1 = (((r1[x0 * xs] * a0 + r1[x1 * xs] * a1) >> 4) * rb1[y]) >> 16;
                level = (t0 + t1 + 2) >> 2;
            }
            // PyTorch CUDA divides by a scalar as a product with its float reciprocal (`x / 255` = `x * (1 / 255)`)
            const float v = __fmul_rn(__fsub_rn(__fmul_rn((float)(level & 255), 1.f / 255.f), 0.5f), 2.f);
            if constexpr (sizeof(T) == 2) {
                at(c, y) = __float2half_rn(v);
            } else {
                at(c, y) = v;
            }
        }
    }
}

#define REC_LINES(name, T, NHWC)                                                                                        \
    extern "C" __global__ void __launch_bounds__(256) name(const long long* meta, T* out, int width) {                  \
        rec_lines<T, NHWC>(meta, out, width);                                                                           \
    }
REC_LINES(rec_lines, float, false)
REC_LINES(rec_lines_f16, __half, false)
REC_LINES(rec_lines_nhwc_f16, __half, true)

// The detector input of `fastforks.ocr._runner.det_input` in one launch: a uint8 BGR page [3, H, W] (any strides)
// resized to h x w with OpenCV's linear resize (identity and the exact 2x shrink as OpenCV; taps from
// `fastforks.detection._cv2_resize`), then `x * k[c] + b[c]` in float32 with two roundings as PyTorch CUDA, stored as T,
// NCHW or NHWC (the channels-last detector's layout: no layout pass before its stem).
template <typename T, bool NHWC>
__device__ __forceinline__ void det_page(const unsigned char* __restrict__ src, long long cs, long long ys, long long xs,
                                         int hin, int win, const long long* __restrict__ x0, const long long* __restrict__ x1,
                                         const int* __restrict__ a0, const int* __restrict__ a1,
                                         const long long* __restrict__ y0, const long long* __restrict__ y1,
                                         const int* __restrict__ b0, const int* __restrict__ b1, T* __restrict__ out,
                                         int h, int w, float k0, float k1, float k2, float c0, float c1, float c2) {
    const long long n = 3LL * h * w;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        const int x = NHWC ? (int)((i / 3) % w) : (int)(i % w), y = NHWC ? (int)(i / (3LL * w)) : (int)((i / w) % h),
                  c = NHWC ? (int)(i % 3) : (int)(i / ((long long)h * w));
        const unsigned char* p = src + c * cs;
        int level;
        if (hin == h && win == w) {
            level = p[y * ys + x * xs];
        } else if (hin == 2 * h && win == 2 * w) {
            const unsigned char* q = p + 2 * y * ys + 2 * x * xs;
            level = (q[0] + q[xs] + q[ys] + q[ys + xs] + 2) >> 2;
        } else {
            const unsigned char *r0 = p + y0[y] * ys, *r1 = p + y1[y] * ys;
            const long long l = x0[x] * xs, r = x1[x] * xs;
            const int t0 = (((r0[l] * a0[x] + r0[r] * a1[x]) >> 4) * b0[y]) >> 16;
            const int t1 = (((r1[l] * a0[x] + r1[r] * a1[x]) >> 4) * b1[y]) >> 16;
            level = (t0 + t1 + 2) >> 2;
        }
        const float k = c == 0 ? k0 : c == 1 ? k1 : k2, b = c == 0 ? c0 : c == 1 ? c1 : c2;
        const float v = __fadd_rn(__fmul_rn((float)(level & 255), k), b);
        if constexpr (sizeof(T) == 2) {
            out[i] = __float2half_rn(v);
        } else {
            out[i] = v;
        }
    }
}

#define DET_PAGE(name, T, NHWC)                                                                                         \
    extern "C" __global__ void __launch_bounds__(256)                                                                   \
        name(const unsigned char* src, long long cs, long long ys, long long xs, int hin, int win, const long long* x0, \
             const long long* x1, const int* a0, const int* a1, const long long* y0, const long long* y1, const int* b0, \
             const int* b1, T* out, int h, int w, float k0, float k1, float k2, float c0, float c1, float c2) {          \
        det_page<T, NHWC>(src, cs, ys, xs, hin, win, x0, x1, a0, a1, y0, y1, b0, b1, out, h, w, k0, k1, k2, c0, c1, c2); \
    }
DET_PAGE(det_page_f16, __half, false)
DET_PAGE(det_page_f32, float, false)
DET_PAGE(det_page_nhwc_f16, __half, true)

// Squeeze-excitation gate of a pooled fp16 map x [B, K]: one 1x1 layer y = act(W x + b), W [N, K], per launch; blocks
// of 8 warps over (N / 8, B), one warp per output row (float32 sums). Every step rounds to fp16 like the separate PyTorch
// ops (GEMM output, + bias, x * slope, + offset): se_fc_f16(act 0: relu, 1: hardsigmoid) twice replace ~8 launches.
extern "C" __global__ void __launch_bounds__(256)
    se_fc_f16(const __half* __restrict__ x, const __half* __restrict__ w, const __half* __restrict__ b,
              __half* __restrict__ y, int K, int N, int act, float slope, float offset) {
    const int lane = threadIdx.x & 31, n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n >= N) return;
    const __half *xr = x + (long long)blockIdx.y * K, *wr = w + (long long)n * K;
    float acc = 0.f;
#pragma unroll 8
    for (int i = lane; i < K; i += 32) acc = fmaf(__half2float(wr[i]), __half2float(xr[i]), acc);
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane) return;
    const float z = __half2float(__float2half_rn(__half2float(__float2half_rn(acc)) + __half2float(b[n])));
    const float t = act ? __half2float(__float2half_rn(__half2float(__float2half_rn(z * slope)) + offset)) : z;
    y[(long long)blockIdx.y * N + n] = __float2half_rn(act ? fminf(fmaxf(t, 0.f), 1.f) : fmaxf(z, 0.f));
}

// y = x * s + up(r) of an fp16 map x [B, C, H, W], its gate s [B, C] (null: none) and a residual r (null: none; channels-
// last only, read at (y >> rs, x >> rs): nearest upsampling by 2^rs folded in), 8 halves per thread (16-byte loads):
// channels-last (nhwc 1, C % 8 == 0) or NCHW (H * W % 8 == 0). The product is exact in float32 and every step is rounded
// to fp16, so it equals PyTorch's `x * s` then `+ r` bit for bit; its broadcast multiply on channels-last maps is not
// vectorized (~2x slower) and the add a separate pass.
extern "C" __global__ void se_scale_f16(const uint4* __restrict__ x, const __half* __restrict__ s, const __half* __restrict__ r,
                                        uint4* __restrict__ y, int64_t vecs, int C, int64_t HW, int W, int rs, int nhwc) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < vecs; i += int64_t(blockDim.x) * gridDim.x) {
        const int64_t e = i * 8, b = e / (HW * C);
        uint4 v = x[i];
        __half* h = reinterpret_cast<__half*>(&v);
        if (s && nhwc) {
            const __half* g = s + b * C + e % C;
#pragma unroll
            for (int k = 0; k < 8; ++k) h[k] = __float2half_rn(__half2float(h[k]) * __half2float(g[k]));
        } else if (s) {
            const float g = __half2float(s[e / HW]);
#pragma unroll
            for (int k = 0; k < 8; ++k) h[k] = __float2half_rn(__half2float(h[k]) * g);
        }
        if (r) {
            const int64_t p = e / C % HW;
            const int wr = W >> rs;
            const int64_t hr = HW / W >> rs;
            uint4 u = *reinterpret_cast<const uint4*>(r + ((b * hr + (p / W >> rs)) * wr + (p % W >> rs)) * C + e % C);
            const __half* q = reinterpret_cast<const __half*>(&u);
#pragma unroll
            for (int k = 0; k < 8; ++k) h[k] = __float2half_rn(__half2float(h[k]) + __half2float(q[k]));
        }
        y[i] = v;
    }
}

// Channel concat of up to 4 fp16 maps into a channels-last [B, C, H, W] output, 8 channels per thread (16-byte loads and
// stores). Source k: c_k channels (% 8, 0 = unused), element strides (n_k, h_k, w_k) with channel stride 1, read at
// (y >> s_k, x >> s_k) (nearest upsampling by 2^s_k folded in). A pure copy: bit-equal to `torch.cat`. PyTorch's cat of
// channels-last maps runs a strided generic copy (PP-OCRv6-small detector stem: 0.8 ms for 50 MB). s_k = -1: the 2 x 2
// stride-1 SAME max pool of source k (window (y..y+1, x..x+1), out-of-range taps skipped, fvm_conv's tap order and
// __hmax2 from -inf), so the detector stem's pool output is never written. out's pixel stride is ldo >= C channels: the
// first C channels of a wider buffer whose last channels a convolution writes in place (the stem's last source).
extern "C" __global__ void cat_nhwc_f16(uint4* __restrict__ out, int H, int W, int C, int ldo, int64_t vecs,
                                        const __half* p0, int c0, int64_t n0, int64_t h0, int64_t w0, int s0,
                                        const __half* p1, int c1, int64_t n1, int64_t h1, int64_t w1, int s1,
                                        const __half* p2, int c2, int64_t n2, int64_t h2, int64_t w2, int s2,
                                        const __half* p3, int c3, int64_t n3, int64_t h3, int64_t w3, int s3) {
    const int cv = C >> 3;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < vecs; i += int64_t(blockDim.x) * gridDim.x) {
        const int64_t px = i / cv;
        int ch = int(i - px * cv) << 3;
        uint4* o = out + px * (ldo >> 3) + (ch >> 3);
        const int x = int(px % W), y = int(px / W % H);
        const int64_t b = px / (int64_t(H) * W);
        const __half* p;
        int s;
        int64_t hs, ws;
        if (ch < c0) {
            p = p0 + b * n0, s = s0, hs = h0, ws = w0;
        } else if ((ch -= c0) < c1) {
            p = p1 + b * n1, s = s1, hs = h1, ws = w1;
        } else if ((ch -= c1) < c2) {
            p = p2 + b * n2, s = s2, hs = h2, ws = w2;
        } else {
            ch -= c2;
            p = p3 + b * n3, s = s3, hs = h3, ws = w3;
        }
        if (s >= 0) {
            *o = *reinterpret_cast<const uint4*>(p + (y >> s) * hs + (x >> s) * ws + ch);
            continue;
        }
        __half2 m[4];
        for (int k = 0; k < 4; ++k) m[k] = __half2(__ushort_as_half(0xfc00), __ushort_as_half(0xfc00));
        for (int r = y; r < y + 2 && r < H; ++r) {
            for (int c = x; c < x + 2 && c < W; ++c) {
                const uint4 v = *reinterpret_cast<const uint4*>(p + r * hs + c * ws + ch);
                const __half2* hv = reinterpret_cast<const __half2*>(&v);
                for (int k = 0; k < 4; ++k) m[k] = __hmax2(m[k], hv[k]);
            }
        }
        *o = *reinterpret_cast<const uint4*>(m);
    }
}

// Depthwise K x K convolution, row stride SH (1 or 2), column stride 1, zero padding (ph, pw), channels-last fp16
// x [B, H, W, C] (C % 2 == 0), weights [K, K, C], bias [C] or null, y [B, P, Q, C] with pixel stride 2 * ldy2 (a channel
// slice of a wider buffer, or ldy2 == C2). One thread = 2 channels x R rows x 8 consecutive outputs: each input row
// segment is loaded once for the 8 outputs of all R rows (fvm_conv's dwconv_tw reloads inputs and weights per output
// pair: PP-OCRv6-medium's 9x9 at 256 x 272 x 480 1.8 ms, one row per thread 1.38, two 0.91).
// fp32 sums from the bias, taps in row-major order per output (input rows ascending), act 0 none / 1 relu / 4 hardswish,
// rounded to fp16, then with `aff` fp16(y * fa + fc): fvm_conv's dwconv and affine_act bit for bit.
template <int K, int R, int SH>
__device__ __forceinline__ void dw_nhwc(const __half2* __restrict__ x, const __half2* __restrict__ w,
                                        const __half2* __restrict__ b, __half2* __restrict__ y, int H, int W, int C2,
                                        int P, int Q, int ph, int pw, int act, int aff, float fa, float fc, int ldy2,
                                        int64_t total) {
    constexpr int OW = 8, L = OW + K - 1;
    const int qt = (Q + OW - 1) / OW, pt = (P + R - 1) / R;
    const bool i32 = total <= 0x7fffffff;  // 32-bit index math (64-bit divisions cost ~100 instructions each)
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += int64_t(blockDim.x) * gridDim.x) {
        int c, q0, p0;
        int64_t n;
        if (i32) {
            const unsigned u = unsigned(i), t1 = u / unsigned(C2), t2 = t1 / unsigned(qt);
            c = int(u - t1 * unsigned(C2));
            q0 = int(t1 - t2 * unsigned(qt)) * OW;
            p0 = int(t2 % unsigned(pt)) * R;
            n = t2 / unsigned(pt);
        } else {
            c = int(i % C2);
            int64_t t = i / C2;
            q0 = int(t % qt) * OW;
            t /= qt;
            p0 = int(t % pt) * R;
            n = t / pt;
        }
        float2 acc[R][OW];
        const float2 bias = b ? __half22float2(b[c]) : make_float2(0.f, 0.f);
#pragma unroll
        for (int j = 0; j < R; ++j)
#pragma unroll
            for (int o = 0; o < OW; ++o) acc[j][o] = bias;
        constexpr int HI = (R - 1) * SH + K;  // input rows of the R output rows
        __half2 nv[L];                         // the next input row, loaded one row ahead (raw fp16)
        const auto fetch = [&](int hi) {
            const int h = p0 * SH - ph + hi;
            const bool in = h >= 0 && h < H;
            const __half2* row = x + (n * H + (in ? h : 0)) * W * C2 + c;
#pragma unroll
            for (int l = 0; l < L; ++l) {
                const int ww = q0 - pw + l;
                nv[l] = in && ww >= 0 && ww < W ? row[int64_t(ww) * C2] : __floats2half2_rn(0.f, 0.f);
            }
        };
        fetch(0);
#pragma unroll
        for (int hi = 0; hi < HI; ++hi) {
            const int h = p0 * SH - ph + hi;
            float2 v[L];
#pragma unroll
            for (int l = 0; l < L; ++l) v[l] = __half22float2(nv[l]);
            if (hi + 1 < HI) fetch(hi + 1);
            if (h < 0 || h >= H) continue;
#pragma unroll
            for (int j = 0; j < R; ++j) {
                const int r = hi - j * SH;  // output row p0 + j's tap row
                if (r < 0 || r >= K) continue;
#pragma unroll
                for (int s = 0; s < K; ++s) {
                    const float2 g = __half22float2(w[(r * K + s) * C2 + c]);
#pragma unroll
                    for (int o = 0; o < OW; ++o) {
                        acc[j][o].x += v[o + s].x * g.x;
                        acc[j][o].y += v[o + s].y * g.y;
                    }
                }
            }
        }
#pragma unroll
        for (int j = 0; j < R; ++j) {
            if (p0 + j >= P) break;
            __half2* out = y + ((n * P + p0 + j) * Q + q0) * ldy2 + c;
#pragma unroll
            for (int o = 0; o < OW; ++o) {
                if (q0 + o >= Q) break;
                float2 a = acc[j][o];
                if (act == 1) a = make_float2(fmaxf(a.x, 0.f), fmaxf(a.y, 0.f));
                if (act == 4)
                    a = make_float2(a.x * fminf(fmaxf(a.x + 3.f, 0.f), 6.f) * (1.f / 6.f),
                                    a.y * fminf(fmaxf(a.y + 3.f, 0.f), 6.f) * (1.f / 6.f));
                __half2 h = __floats2half2_rn(a.x, a.y);
                if (aff) {
                    const float2 f = __half22float2(h);
                    h = __floats2half2_rn(f.x * fa + fc, f.y * fa + fc);
                }
                out[int64_t(o) * ldy2] = h;
            }
        }
    }
}

#define DW_NHWC(NAME, K, R, SH)                                                                                         \
    extern "C" __global__ void __launch_bounds__(128, 4) NAME(const __half2* x, const __half2* w, const __half2* b,    \
                                                             __half2* y, int H, int W, int C2, int P, int Q, int ph,   \
                                                             int pw, int act, int aff, float fa, float fc, int ldy2,   \
                                                             int64_t total) {                                          \
        dw_nhwc<K, R, SH>(x, w, b, y, H, W, C2, P, Q, ph, pw, act, aff, fa, fc, ldy2, total);                         \
    }
DW_NHWC(dw_nhwc3_f16, 3, 4, 1)  // 3 x 3 with stride 2 as fast as dwconv_tw: not instantiated
DW_NHWC(dw_nhwc5_f16, 5, 2, 1)  // rows per thread: more spill the 4-block register limit (3 rows with the hardswish epilogue)
DW_NHWC(dw_nhwc5s2_f16, 5, 2, 2)
DW_NHWC(dw_nhwc7_f16, 7, 2, 1)
DW_NHWC(dw_nhwc9_f16, 9, 2, 1)

// Direct convolution for few channels (the PP-HGNetV2 stems: 3 -> 16..64 3x3 stride 2, 24 -> 12 and 12 -> 24 2x2 SAME),
// channels-last fp16 x [B, H, W, Ci], weight [Co, R, S, Ci] (Co * R * S * Ci <= 4096, Co % 4 == 0), bias [Co] or null,
// zero padding (ph, pw before; the far side by bounds), y [B, P, Q, Co]. One thread = one output pixel x 4 output
// channels (32-bit indices); the weight sits in shared memory as fp32 [R, S, Ci, Co] (one float4 per tap). fp32 sums
// from the bias, act 0 none / 1 relu / 5 exact gelu (fvm_conv's codes). cuDNN ran them as generic kernels after an `F.pad` copy (SAME) plus a separate relu (v6-small 1.1 ms).
__device__ __forceinline__ float gelu(float v) { return 0.5f * v * (1.f + erff(v * 0.70710678118654752f)); }

__device__ __forceinline__ float4 fma4(float v, float4 g, float4 a) {
    return make_float4(fmaf(v, g.x, a.x), fmaf(v, g.y, a.y), fmaf(v, g.z, a.z), fmaf(v, g.w, a.w));
}

template <int R_, int S_, int CI, int V>  // 0: the runtime size (the common stems unroll fully); V channels per thread
__device__ __forceinline__ void conv_small_body(const __half* __restrict__ x, const float* ws,
                                                const __half* __restrict__ bias, __half* __restrict__ y, int H, int W,
                                                int ci_, int Co, int r_, int s_, int sh, int sw, int ph, int pw, int P,
                                                int Q, int act, int total) {
    const int R = R_ ? R_ : r_, S = S_ ? S_ : s_, Ci = CI ? CI : ci_, cv = Co / V, c4 = Co >> 2;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += blockDim.x * gridDim.x) {
        const int g = i % cv, pix = i / cv, q = pix % Q, p = (pix / Q) % P, b = pix / (P * Q);
        float4 a[V / 4];  // channel group (4 channels) g + j * cv: a warp's weight reads and stores stay contiguous
#pragma unroll
        for (int j = 0; j < V / 4; ++j) {
            const int o = 4 * (g + j * cv);
            a[j] = bias == nullptr ? make_float4(0.f, 0.f, 0.f, 0.f)
                                   : make_float4(__half2float(bias[o]), __half2float(bias[o + 1]),
                                                 __half2float(bias[o + 2]), __half2float(bias[o + 3]));
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int h = p * sh - ph + r;
            if (h < 0 || h >= H) continue;
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const int u = q * sw - pw + s;
                if (u < 0 || u >= W) continue;
                const __half* xp = x + (size_t(b * H + h) * W + u) * Ci;
                const float4* wp = reinterpret_cast<const float4*>(ws + (r * S + s) * Ci * Co) + g;
                if constexpr (CI % 4 == 0 && CI > 0) {  // 8-byte input loads (the pixel stride 2 * Ci bytes keeps them aligned)
#pragma unroll
                    for (int k = 0; k < CI / 4; ++k) {
                        const uint2 raw = reinterpret_cast<const uint2*>(xp)[k];
                        const float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
                        const float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
                        const float v[4] = {v01.x, v01.y, v23.x, v23.y};
#pragma unroll
                        for (int e = 0; e < 4; ++e)
#pragma unroll
                            for (int j = 0; j < V / 4; ++j) a[j] = fma4(v[e], wp[(4 * k + e) * c4 + j * cv], a[j]);
                    }
                } else {
#pragma unroll
                    for (int ci = 0; ci < Ci; ++ci) {
                        const float v = __half2float(xp[ci]);
#pragma unroll
                        for (int j = 0; j < V / 4; ++j) a[j] = fma4(v, wp[ci * c4 + j * cv], a[j]);
                    }
                }
            }
        }
#pragma unroll
        for (int j = 0; j < V / 4; ++j) {
            float4& t = a[j];
            if (act == 1) t = make_float4(fmaxf(t.x, 0.f), fmaxf(t.y, 0.f), fmaxf(t.z, 0.f), fmaxf(t.w, 0.f));
            if (act == 5) t = make_float4(gelu(t.x), gelu(t.y), gelu(t.z), gelu(t.w));
            const __half2 lo = __floats2half2_rn(t.x, t.y), hi = __floats2half2_rn(t.z, t.w);
            uint2 o;
            o.x = *reinterpret_cast<const unsigned*>(&lo);
            o.y = *reinterpret_cast<const unsigned*>(&hi);
            reinterpret_cast<uint2*>(y + size_t(pix) * Co)[g + j * cv] = o;
        }
    }
}

// vec: output channels per thread (Co % vec == 0; the unrolled stems 8 to 32, else 4), so fewer threads reload each
// input pixel (the 3 -> 64 stem at vec 4: 16 threads per pixel, 0.50 ms; at 32: 0.30).
extern "C" __global__ void __launch_bounds__(256)
    conv_small_f16(const __half* __restrict__ x, const __half* __restrict__ w, const __half* __restrict__ bias,
                   __half* __restrict__ y, int H, int W, int Ci, int Co, int R, int S, int sh, int sw, int ph, int pw,
                   int P, int Q, int act, int total, int vec) {
    __shared__ __align__(16) float ws[4096];
    const int taps = R * S * Ci;
    for (int j = threadIdx.x; j < taps * Co; j += blockDim.x) ws[j] = __half2float(w[(j % Co) * taps + j / Co]);
    __syncthreads();
#define CONV_SMALL(R_, S_, CI, V) conv_small_body<R_, S_, CI, V>(x, ws, bias, y, H, W, Ci, Co, R, S, sh, sw, ph, pw, P, Q, act, total)
    if (R == 3 && S == 3 && Ci == 3 && vec == 32)
        CONV_SMALL(3, 3, 3, 32);
    else if (R == 3 && S == 3 && Ci == 3 && vec == 24)
        CONV_SMALL(3, 3, 3, 24);
    else if (R == 3 && S == 3 && Ci == 3 && vec == 16)
        CONV_SMALL(3, 3, 3, 16);
    else if (R == 3 && S == 3 && Ci == 3 && vec == 8)
        CONV_SMALL(3, 3, 3, 8);
    else if (R == 2 && S == 2 && Ci == 12 && vec == 24)
        CONV_SMALL(2, 2, 12, 24);
    else if (R == 2 && S == 2 && Ci == 12 && vec == 8)
        CONV_SMALL(2, 2, 12, 8);
    else if (R == 2 && S == 2 && Ci == 24 && vec == 12)
        CONV_SMALL(2, 2, 24, 12);
    else if (R == 2 && S == 2 && Ci == 24 && vec == 8)
        CONV_SMALL(2, 2, 24, 8);
    else
        CONV_SMALL(0, 0, 0, 4);
#undef CONV_SMALL
}

// PP-OCR's DB head tail: conv transpose 2x2/2 (C -> C, bias, relu) -> conv transpose 2x2/2 (C -> 1) + bias -> sigmoid,
// the 2x middle map never stored. One warp = 16 input pixels, both stages on tensor cores (mma m16n8k16, fp32 sums):
// [16 px, C] x [C, C] per first-stage tap s, the middle tile (+ bias, relu, rounded to fp16 as when it is stored) is
// the A operand of [16 px, C] x [C, 4 (pad 8)]. x channels-last [N, H, W, C], w1 [(s, m), C], w2 [m, (e, f)].
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t relu_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(fmaxf(a, 0.f), fmaxf(b, 0.f));
    return *reinterpret_cast<const uint32_t*>(&h);
}

template <int C>
__device__ __forceinline__ void db_head_tc(const __half* __restrict__ x, const __half* w1s, const __half* w2s,
                                           const float* b1s, float b2, __half* __restrict__ y, int H, int W, int npix) {
    constexpr int KS = (C + 15) / 16, NT = C / 8, KS2 = (NT + 1) / 2, LD = KS * 16 + 8, LD2 = KS2 * 16 + 8;
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int warps = gridDim.x * (blockDim.x >> 5);
    const auto ld = [&](int p, int k) -> uint32_t {
        return p < npix && k < C ? *reinterpret_cast<const uint32_t*>(x + (size_t)p * C + k) : 0u;
    };
    for (int tile = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); tile * 16 < npix; tile += warps) {
        const int p0 = tile * 16 + g, p1 = p0 + 8;
        uint32_t a[KS][4];
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            const int k = ks * 16 + 2 * t;
            a[ks][0] = ld(p0, k), a[ks][1] = ld(p1, k), a[ks][2] = ld(p0, k + 8), a[ks][3] = ld(p1, k + 8);
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            float c[NT][4];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                c[nt][0] = c[nt][1] = c[nt][2] = c[nt][3] = 0.f;
                const __half* wr = w1s + (s * C + nt * 8 + g) * LD + 2 * t;
#pragma unroll
                for (int ks = 0; ks < KS; ++ks)
                    mma16816(c[nt], a[ks], *reinterpret_cast<const uint32_t*>(wr + ks * 16),
                             *reinterpret_cast<const uint32_t*>(wr + ks * 16 + 8));
            }
            uint32_t m[KS2][4];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const float bb0 = b1s[s * C + nt * 8 + 2 * t], bb1 = b1s[s * C + nt * 8 + 2 * t + 1];
                m[nt / 2][(nt & 1) * 2] = relu_h2(c[nt][0] + bb0, c[nt][1] + bb1);
                m[nt / 2][(nt & 1) * 2 + 1] = relu_h2(c[nt][2] + bb0, c[nt][3] + bb1);
            }
            if (NT & 1) m[KS2 - 1][2] = m[KS2 - 1][3] = 0u;
            float o[4] = {0.f, 0.f, 0.f, 0.f};
            const __half* wr = w2s + g * LD2 + 2 * t;
#pragma unroll
            for (int ks = 0; ks < KS2; ++ks)
                mma16816(o, m[ks], *reinterpret_cast<const uint32_t*>(wr + ks * 16),
                         *reinterpret_cast<const uint32_t*>(wr + ks * 16 + 8));
            if (t < 2) {  // columns e = 2t, 2t + 1: output row 2 (2h + i) + t, columns 2 (2w + j) + (0, 1)
                const int OW = 4 * W;
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int p = r ? p1 : p0;
                    if (p >= npix) continue;
                    const int hw = H * W, n = p / hw, q = p - n * hw, h = q / W, w = q - h * W;
                    const int row = 2 * (2 * h + (s >> 1)) + t, col = 2 * (2 * w + (s & 1));
                    const float v0 = 1.f / (1.f + __expf(-(o[2 * r] + b2))), v1 = 1.f / (1.f + __expf(-(o[2 * r + 1] + b2)));
                    *reinterpret_cast<__half2*>(y + (size_t)n * hw * 16 + (size_t)row * OW + col) = __floats2half2_rn(v0, v1);
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
    db_head_f16(const __half* __restrict__ x, const __half* __restrict__ w1, const __half* __restrict__ b1,
                const __half* __restrict__ w2, const __half* __restrict__ b2, __half* __restrict__ y, int H, int W,
                int C, int npix) {
    __shared__ __align__(16) __half w1s[4 * 64 * 72];
    __shared__ __align__(16) __half w2s[8 * 72];
    __shared__ float b1s[256];
    const int ks = (C + 15) / 16, ld = ks * 16 + 8, ld2 = ((C / 8 + 1) / 2) * 16 + 8;
    for (int j = threadIdx.x; j < 4 * C * ld; j += blockDim.x) {
        const int row = j / ld, k = j - row * ld;
        w1s[j] = k < C ? w1[row * C + k] : __float2half(0.f);
    }
    for (int j = threadIdx.x; j < 8 * ld2; j += blockDim.x) {
        const int e = j / ld2, k = j - e * ld2;
        w2s[j] = e < 4 && k < C ? w2[k * 4 + e] : __float2half(0.f);
    }
    for (int j = threadIdx.x; j < 4 * C; j += blockDim.x) b1s[j] = __half2float(b1[j]);
    __syncthreads();
    const float bias2 = __half2float(*b2);
    if (C == 16)
        db_head_tc<16>(x, w1s, w2s, b1s, bias2, y, H, W, npix);
    else if (C == 24)
        db_head_tc<24>(x, w1s, w2s, b1s, bias2, y, H, W, npix);
    else if (C == 32)
        db_head_tc<32>(x, w1s, w2s, b1s, bias2, y, H, W, npix);
    else
        db_head_tc<64>(x, w1s, w2s, b1s, bias2, y, H, W, npix);
}

// The greedy CTC step of fp16 logits rows [rows, C] (+ an fp16 bias [C], null: none, rounded to fp16 as PyTorch's add),
// `F.softmax(x + b, -1).max(-1)` without the probability map: p = the largest fp16 probability (as float32), k its first
// index. One block per row, read from DRAM once (the exp sum and the ties again from L2). PyTorch's probabilities are
// fp16(exp(x_i - m) / s) with m the row maximum and s the float32 sum of exp(x_j - m), so the largest is fp16(1 / s) and
// k the first i whose probability rounds to it (near-equal logits tie in fp16). s is summed in another order than
// PyTorch's: p may differ in the last fp16 bit.
__device__ __forceinline__ float block_reduce(float v, bool is_max, float* red) {
    for (int o = 16; o; o >>= 1) {
        const float u = __shfl_xor_sync(0xffffffffu, v, o);
        v = is_max ? fmaxf(v, u) : v + u;
    }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    v = red[0];
    for (int w = 1; w < int(blockDim.x >> 5); ++w) v = is_max ? fmaxf(v, red[w]) : v + red[w];
    return v;
}

template <typename F>
__device__ __forceinline__ void row_each(const __half* __restrict__ row, const __half* __restrict__ b, int C, F f) {
    const auto at = [&](__half h, int i) {
        f(b ? __half2float(__float2half_rn(__half2float(h) + __half2float(b[i]))) : __half2float(h), i);
    };
    const int head = min(C, int((16 - (reinterpret_cast<uintptr_t>(row) & 15)) & 15) >> 1);
    const int vecs = (C - head) >> 3;
    for (int i = threadIdx.x; i < head; i += blockDim.x) at(row[i], i);
    const uint4* v = reinterpret_cast<const uint4*>(row + head);
    for (int j = threadIdx.x; j < vecs; j += blockDim.x) {
        const uint4 u = v[j];
        const __half* h = reinterpret_cast<const __half*>(&u);
#pragma unroll
        for (int t = 0; t < 8; ++t) at(h[t], head + j * 8 + t);
    }
    for (int i = head + vecs * 8 + threadIdx.x; i < C; i += blockDim.x) at(row[i], i);
}

extern "C" __global__ void __launch_bounds__(256) softmax_best_f16(const __half* __restrict__ x, const __half* __restrict__ b,
                                                                   float* __restrict__ p, int64_t* __restrict__ k, int C) {
    __shared__ float red[8];
    __shared__ int first;
    const __half* row = x + int64_t(blockIdx.x) * C;
    float m = -INFINITY, s = 0.f;
    row_each(row, b, C, [&](float v, int) { m = fmaxf(m, v); });
    m = block_reduce(m, true, red);
    row_each(row, b, C, [&](float v, int) { s += expf(v - m); });
    s = block_reduce(s, false, red);
    const __half q = __float2half_rn(1.f / s);
    if (threadIdx.x == 0) first = C;
    __syncthreads();
    int at = C;
    row_each(row, b, C, [&](float v, int i) {
        if (i < at && v >= m - 0.01f && __heq(__float2half_rn(expf(v - m) / s), q)) at = i;
    });
    atomicMin(&first, at);
    __syncthreads();
    if (threadIdx.x == 0) {
        p[blockIdx.x] = __half2float(q);
        k[blockIdx.x] = first;
    }
}
