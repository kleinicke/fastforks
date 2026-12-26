// Detection kernels. RT-DETR / D-FINE: deformable cross-attention core in one pass (fp32 math, one fp16 rounding of the output):
//   w   = softmax(logits) over the head's points (all levels)
//   loc = ref_xy + off * scale[p] * ref_wh * offset_scale
//   out = sum_p w_p * grid_sample(map_level(p), 2 * loc - 1)   (bilinear, zeros padding, align_corners=False)
// The maps are read in place through strides: element (b, head, c, y, x) of level l is
//   ptr_l[b * sb_l + head * sh_l + c * sc_l + y * sy_l + x * sx_l].
// One thread per (row = b * Q + q, head, 8 channels); out is [rows, heads * dh], dh a multiple of 8.
#include <cuda_fp16.h>
#include <stdint.h>

struct Level {
    const __half* p;
    int h, w, n;
    long long sb, sh, sc, sy, sx;
};

struct Taps {
    float v[8];
};

// Eight channels of one map element (zeros outside); `packed`: they are neighbours in memory, 16-byte aligned.
__device__ __forceinline__ Taps tap8(const Level& L, bool packed, long long base, int x, int y) {
    Taps r = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};
    if (x < 0 || x >= L.w || y < 0 || y >= L.h) return r;
    const __half* p = L.p + base + y * L.sy + x * L.sx;
    if (packed) {
        const uint4 u = *(const uint4*)p;
        const __half2* h = (const __half2*)&u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(h[i]);
            r.v[2 * i] = f.x;
            r.v[2 * i + 1] = f.y;
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) r.v[i] = __half2float(p[i * L.sc]);
    }
    return r;
}

struct Levels {  // by value: read from the parameters, an array filled from arguments would sit on the stack
    Level v[4];
};

extern "C" __global__ void __launch_bounds__(256) detr_deform(
    const __half* off, const __half* logits, const __half* ref, const __half* scale, __half* out, int off_row,
    int logit_row, int queries, int heads, int dh, int levels, long long total, float offset_scale, Levels lv) {
    const long long t = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (t >= total) return;
    const int c = (int)(t % dh);
    const long long rh = t / dh;
    const int head = (int)(rh % heads);
    const long long row = rh / heads;
    const long long b = row / queries;
    int n = 0;
    for (int l = 0; l < levels; ++l) n += lv.v[l].n;
    const __half* lg = logits + row * logit_row + (long long)head * n;
    const __half* o = off + row * off_row + (long long)head * n * 2;
    float m = -INFINITY;
    for (int j = 0; j < n; ++j) m = fmaxf(m, __half2float(lg[j]));
    float s = 0.f;
    for (int j = 0; j < n; ++j) s += __expf(__half2float(lg[j]) - m);
    const float inv = 1.f / s;
    const float rx = __half2float(ref[row * 4]), ry = __half2float(ref[row * 4 + 1]);
    const float rw = __half2float(ref[row * 4 + 2]) * offset_scale, rhh = __half2float(ref[row * 4 + 3]) * offset_scale;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int j = 0;
    for (int l = 0; l < levels; ++l) {
        const Level& L = lv.v[l];
        const long long base = b * L.sb + head * L.sh + c * L.sc;
        const bool packed = L.sc == 1 && (((unsigned long long)(L.p + base) | (L.sy * 2) | (L.sx * 2)) & 15) == 0;
        for (int k = 0; k < L.n; ++k, ++j) {
            const float sc = __half2float(scale[j]);
            const float lx = rx + __half2float(o[2 * j]) * sc * rw;
            const float ly = ry + __half2float(o[2 * j + 1]) * sc * rhh;
            const float x = lx * L.w - 0.5f, y = ly * L.h - 0.5f;
            const float xf = floorf(x), yf = floorf(y);
            const int x0 = (int)xf, y0 = (int)yf;
            const float ax = x - xf, ay = y - yf;
            const float w = __expf(__half2float(lg[j]) - m) * inv;
            const Taps a = tap8(L, packed, base, x0, y0), b1 = tap8(L, packed, base, x0 + 1, y0);
            const Taps c0 = tap8(L, packed, base, x0, y0 + 1), d = tap8(L, packed, base, x0 + 1, y0 + 1);
#pragma unroll
            for (int i = 0; i < 8; ++i)
                acc[i] += w * ((1.f - ay) * ((1.f - ax) * a.v[i] + ax * b1.v[i]) + ay * ((1.f - ax) * c0.v[i] + ax * d.v[i]));
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) out[t + i] = __float2half(acc[i]);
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

__device__ __forceinline__ float lane(const uint4& v, int k) {
    const unsigned w = (&v.x)[k >> 1];
    return __half2float(__ushort_as_half((unsigned short)((k & 1) ? w >> 16 : w)));
}

// detectron2's ROIPooler: torchvision's roi_align (aligned, sampling_ratio 0: as many samples as a cell has map pixels)
// of each box on its map: lv.v[level[r]], channels-last, stride 4 << level. fp32 math, one fp16 rounding of the output.
// One thread: 8 channels of one of the side x side cells; out: element (r, c, y, x) at r * cells * C + c * sc + y * sy + x * sx.
extern "C" __global__ void __launch_bounds__(256) roi_pool(const float* boxes, const long long* level, __half* out,
                                                           int channels, int side, int sc, int sy, int sx,
                                                           long long total, Levels lv) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const int groups = channels / 8, cells = side * side;
    const int c = (int)(t % groups) * 8;
    const long long g = t / groups, r = g / cells;
    const int cell = (int)(g % cells), py = cell / side, px = cell % side;
    const int l = (int)level[r];
    const Level& L = lv.v[l];
    const float scale = 1.f / (float)(4 << l);
    const float x0 = boxes[4 * r] * scale - 0.5f, y0 = boxes[4 * r + 1] * scale - 0.5f;
    const float bw = (boxes[4 * r + 2] * scale - 0.5f - x0) / (float)side;
    const float bh = (boxes[4 * r + 3] * scale - 0.5f - y0) / (float)side;
    const int nx = (int)ceilf(bw), ny = (int)ceilf(bh);
    const __half* f = L.p + c;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int iy = 0; iy < ny; ++iy) {
        float y = y0 + py * bh + (iy + 0.5f) * bh / (float)ny;
        if (y < -1.f || y > L.h) continue;
        y = fmaxf(y, 0.f);
        const int ya = min((int)y, L.h - 1), yb = min(ya + 1, L.h - 1);
        const float ly = ya == yb ? 0.f : y - ya, hy = 1.f - ly;
        for (int ix = 0; ix < nx; ++ix) {
            float x = x0 + px * bw + (ix + 0.5f) * bw / (float)nx;
            if (x < -1.f || x > L.w) continue;
            x = fmaxf(x, 0.f);
            const int xa = min((int)x, L.w - 1), xb = min(xa + 1, L.w - 1);
            const float lx = xa == xb ? 0.f : x - xa, hx = 1.f - lx;
            const uint4 v0 = *(const uint4*)(f + ya * L.sy + xa * L.sx), v1 = *(const uint4*)(f + ya * L.sy + xb * L.sx);
            const uint4 v2 = *(const uint4*)(f + yb * L.sy + xa * L.sx), v3 = *(const uint4*)(f + yb * L.sy + xb * L.sx);
            const float w0 = hy * hx, w1 = hy * lx, w2 = ly * hx, w3 = ly * lx;
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] += w0 * lane(v0, k) + w1 * lane(v1, k) + w2 * lane(v2, k) + w3 * lane(v3, k);
        }
    }
    const float count = (float)max(nx * ny, 1);
    __half* o = out + r * cells * channels + py * sy + px * sx;
#pragma unroll
    for (int k = 0; k < 8; ++k) o[(c + k) * sc] = __float2half(acc[k] / count);
}
