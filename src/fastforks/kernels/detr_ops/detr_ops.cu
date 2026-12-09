// RT-DETR / D-FINE kernels. Deformable cross-attention core in one pass (fp32 math, one fp16 rounding of the output):
//   w   = softmax(logits) over the head's points (all levels)
//   loc = ref_xy + off * scale[p] * ref_wh * offset_scale
//   out = sum_p w_p * grid_sample(map_level(p), 2 * loc - 1)   (bilinear, zeros padding, align_corners=False)
// The maps are read in place through strides: element (b, head, c, y, x) of level l is
//   ptr_l[b * sb_l + head * sh_l + c * sc_l + y * sy_l + x * sx_l].
// One thread per (row = b * Q + q, head, channel); out is [rows, heads * dh].
#include <cuda_fp16.h>
#include <stdint.h>

struct Level {
    const __half* p;
    int h, w, n;
    long long sb, sh, sc, sy, sx;
};

__device__ __forceinline__ float tap(const Level& L, long long base, int x, int y) {
    return (x >= 0 && x < L.w && y >= 0 && y < L.h) ? __half2float(L.p[base + y * L.sy + x * L.sx]) : 0.f;
}

#define LEVEL_ARGS(i)                                                                                              \
    const __half *p##i, int h##i, int w##i, int n##i, long long sb##i, long long sh##i, long long sc##i,          \
        long long sy##i, long long sx##i

extern "C" __global__ void __launch_bounds__(256) detr_deform(
    const __half* off, const __half* logits, const __half* ref, const __half* scale, __half* out, int off_row,
    int logit_row, int queries, int heads, int dh, int levels, long long total, float offset_scale, LEVEL_ARGS(0),
    LEVEL_ARGS(1), LEVEL_ARGS(2), LEVEL_ARGS(3)) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const int c = (int)(t % dh);
    const long long rh = t / dh;
    const int head = (int)(rh % heads);
    const long long row = rh / heads;
    const long long b = row / queries;
    const Level lv[4] = {{p0, h0, w0, n0, sb0, sh0, sc0, sy0, sx0},
                         {p1, h1, w1, n1, sb1, sh1, sc1, sy1, sx1},
                         {p2, h2, w2, n2, sb2, sh2, sc2, sy2, sx2},
                         {p3, h3, w3, n3, sb3, sh3, sc3, sy3, sx3}};
    int n = 0;
    for (int l = 0; l < levels; ++l) n += lv[l].n;
    const __half* lg = logits + row * logit_row + (long long)head * n;
    const __half* o = off + row * off_row + (long long)head * n * 2;
    float m = -INFINITY;
    for (int j = 0; j < n; ++j) m = fmaxf(m, __half2float(lg[j]));
    float s = 0.f;
    for (int j = 0; j < n; ++j) s += __expf(__half2float(lg[j]) - m);
    const float inv = 1.f / s;
    const float rx = __half2float(ref[row * 4]), ry = __half2float(ref[row * 4 + 1]);
    const float rw = __half2float(ref[row * 4 + 2]) * offset_scale, rhh = __half2float(ref[row * 4 + 3]) * offset_scale;
    float acc = 0.f;
    int j = 0;
    for (int l = 0; l < levels; ++l) {
        const Level& L = lv[l];
        const long long base = b * L.sb + head * L.sh + c * L.sc;
        for (int k = 0; k < L.n; ++k, ++j) {
            const float sc = __half2float(scale[j]);
            const float lx = rx + __half2float(o[2 * j]) * sc * rw;
            const float ly = ry + __half2float(o[2 * j + 1]) * sc * rhh;
            const float x = lx * L.w - 0.5f, y = ly * L.h - 0.5f;
            const float xf = floorf(x), yf = floorf(y);
            const int x0 = (int)xf, y0 = (int)yf;
            const float ax = x - xf, ay = y - yf;
            const float v = (1.f - ay) * ((1.f - ax) * tap(L, base, x0, y0) + ax * tap(L, base, x0 + 1, y0)) +
                            ay * ((1.f - ax) * tap(L, base, x0, y0 + 1) + ax * tap(L, base, x0 + 1, y0 + 1));
            acc += __expf(__half2float(lg[j]) - m) * inv * v;
        }
    }
    out[t] = __float2half(acc);
}

// The RT-DETR / D-FINE input step in two launches, bit-exact to `prepare` + `.half()` + channels-last:
//   x = rint(image * 255); x = Pillow bilinear (two fixed-point passes, each rounded and clamped to 0..255);
//   out = half(x / 255), channels-last.
// idx / wt: Pillow's taps of one axis ([n_out, taps] int64 source indices, int32 coefficients in 2^-22).

// First pass: float32 BCHW image -> uint8 BCHW, resized along one axis.
extern "C" __global__ void __launch_bounds__(256) prepare_pass1(const float* src, const long long* idx, const int* wt,
                                                                uint8_t* dst, int height, int width, int out_size,
                                                                int taps, int vertical, long long count) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int out_w = vertical ? width : out_size;
    const int out_h = vertical ? out_size : height;
    const int col = (int)(i % out_w);
    const int row = (int)((i / out_w) % out_h);
    const long long plane = i / out_w / out_h;
    const long long coeff = (long long)(vertical ? row : col) * taps;
    const long long base = plane * height * width + (vertical ? col : (long long)row * width);
    const long long stride = vertical ? width : 1;
    int acc = 1 << 21;
    for (int j = 0; j < taps; ++j) acc += (int)rintf(src[base + idx[coeff + j] * stride] * 255.f) * wt[coeff + j];
    dst[i] = (uint8_t)min(255, max(0, acc >> 22));
}

// Second pass: uint8 BCHW -> float16 channels-last (B, H, W, C memory), resized along the other axis, / 255.
extern "C" __global__ void __launch_bounds__(256) prepare_pass2(const uint8_t* src, const long long* idx, const int* wt,
                                                                __half* dst, int height, int width, int out_size,
                                                                int taps, int vertical, int channels, long long count) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int out_w = vertical ? width : out_size;
    const int out_h = vertical ? out_size : height;
    const int c = (int)(i % channels);
    const long long p = i / channels;
    const int col = (int)(p % out_w);
    const int row = (int)((p / out_w) % out_h);
    const long long b = p / out_w / out_h;
    const long long coeff = (long long)(vertical ? row : col) * taps;
    const long long base = (b * channels + c) * height * width + (vertical ? col : (long long)row * width);
    const long long stride = vertical ? width : 1;
    int acc = 1 << 21;
    for (int j = 0; j < taps; ++j) acc += (int)src[base + idx[coeff + j] * stride] * wt[coeff + j];
    dst[i] = __float2half((float)min(255, max(0, acc >> 22)) / 255.f);
}
