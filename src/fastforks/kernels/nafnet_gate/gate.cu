#include <cuda_fp16.h>
#include <stdint.h>

// NHWC input, kernel-major weights [9, 2C]. Neighboring lanes load neighboring
// channels. Each output thread accumulates one channel from each gate operand.
template<bool cropped>
__device__ __forceinline__ void gate_scalar(const half* input, const half* weight, const half* bias,
        half* output, int h, int w, int c, int64_t count, int core, int src_top, int dst_h, int dst_top) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += int64_t(gridDim.x) * blockDim.x) {
        const int ch = i % c;
        const int64_t pixel = i / c;
        const int x = pixel % w;
        const int64_t row = pixel / w;
        const int rel = cropped ? row % core : row % h;
        const int64_t sample = cropped ? row / core : 0;
        const int y = rel + src_top;
        const int64_t src_pixel = cropped ? (sample * h + y) * w + x : pixel;
        float a = 0.f, b = 0.f;
        #pragma unroll
        for (int dy = -1; dy <= 1; ++dy) {
            #pragma unroll
            for (int dx = -1; dx <= 1; ++dx) {
                if (unsigned(y + dy) < unsigned(h) && unsigned(x + dx) < unsigned(w)) {
                    const int64_t p = (src_pixel + int64_t(dy) * w + dx) * (2 * c) + ch;
                    const int k = ((dy + 1) * 3 + dx + 1) * (2 * c) + ch;
                    a = fmaf(__half2float(input[p]), __half2float(weight[k]), a);
                    b = fmaf(__half2float(input[p + c]), __half2float(weight[k + c]), b);
                }
            }
        }
        const half left = __float2half_rn(a + __half2float(bias[ch]));
        const half right = __float2half_rn(b + __half2float(bias[ch + c]));
        const int64_t dest = cropped ? ((sample * dst_h + dst_top + rel) * w + x) * c + ch : i;
        output[dest] = __hmul(left, right);
    }
}

extern "C" __global__ void depthwise_gate(const half* input, const half* weight, const half* bias,
        half* output, int h, int w, int c, int64_t count) {
    gate_scalar<false>(input, weight, bias, output, h, w, c, count, h, 0, h, 0);
}

extern "C" __global__ void depthwise_gate_rows(const half* input, const half* weight, const half* bias,
        half* output, int h, int w, int c, int core, int src_top, int dst_h, int dst_top, int64_t count) {
    gate_scalar<true>(input, weight, bias, output, h, w, c, count, core, src_top, dst_h, dst_top);
}

// A warp covers 64 channels of four adjacent pixels. The six overlapping taps
// of each input row are loaded once for all four outputs.
template<bool cropped>
__device__ __forceinline__ void gate_vector(const half2* input, const half2* weight,
        const half2* bias, half2* output, int h, int w, int c, int64_t rows, int core, int src_top, int dst_h, int dst_top) {
    const int tiles = (w + 15) / 16;
    const int64_t row = blockIdx.x / tiles;
    if (row >= rows) return;
    const int x0 = (blockIdx.x % tiles) * 16 + threadIdx.y * 4;
    if (x0 >= w) return;
    const int k = blockIdx.y * 32 + threadIdx.x;
    const int rel = cropped ? row % core : row % h;
    const int64_t sample = cropped ? row / core : 0;
    const int y = rel + src_top;
    const int64_t src_row = cropped ? sample * h + y : row;
    float2 a[4] = {}, b[4] = {};
    #pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
        if (unsigned(y + dy) >= unsigned(h)) continue;
        float2 wa[3], wb[3];
        #pragma unroll
        for (int t = 0; t < 3; ++t) {
            const int off = ((dy + 1) * 3 + t) * 2 * c + k;
            wa[t] = __half22float2(weight[off]);
            wb[t] = __half22float2(weight[off + c]);
        }
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            const int x = x0 + i - 1;
            if (unsigned(x) >= unsigned(w)) continue;
            const int64_t off = ((src_row + dy) * w + x) * 2 * c + k;
            const float2 va = __half22float2(input[off]), vb = __half22float2(input[off + c]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int t = i - j;
                if (unsigned(t) < 3) {
                    a[j].x = fmaf(va.x, wa[t].x, a[j].x);
                    a[j].y = fmaf(va.y, wa[t].y, a[j].y);
                    b[j].x = fmaf(vb.x, wb[t].x, b[j].x);
                    b[j].y = fmaf(vb.y, wb[t].y, b[j].y);
                }
            }
        }
    }
    const float2 ba = __half22float2(bias[k]), bb = __half22float2(bias[k + c]);
    const int64_t dest_row = cropped ? sample * dst_h + dst_top + rel : row;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (x0 + j >= w) break;
        const half2 l = __floats2half2_rn(a[j].x + ba.x, a[j].y + ba.y);
        const half2 r = __floats2half2_rn(b[j].x + bb.x, b[j].y + bb.y);
        output[(dest_row * w + x0 + j) * c + k] = __hmul2(l, r);
    }
}

extern "C" __global__ void depthwise_gate_tile(const half2* input, const half2* weight,
        const half2* bias, half2* output, int h, int w, int c, int64_t rows) {
    gate_vector<false>(input, weight, bias, output, h, w, c, rows, h, 0, h, 0);
}

extern "C" __global__ void depthwise_gate_rows_tile(const half2* input, const half2* weight,
        const half2* bias, half2* output, int h, int w, int c, int core, int src_top, int dst_h, int dst_top,
        int64_t rows) {
    gate_vector<true>(input, weight, bias, output, h, w, c, rows, core, src_top, dst_h, dst_top);
}

__device__ __forceinline__ void add(float s[8], uint4 v, float sign) {
    const __half2* pairs = reinterpret_cast<const __half2*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(pairs[i]);
        s[2 * i] += sign * f.x;
        s[2 * i + 1] += sign * f.y;
    }
}

// The means of every `k` neighbors along one axis of n: y[i] = mean(x[i], ..., x[i + k - 1]). A thread slides 8 channels
// along its line, 8 positions of both window ends a time, so that a map of few lines still fills the memory bus.
// Elements between positions (`step`), lines (`line`) and samples (`sample`), of x and of y.
extern "C" __global__ void box_mean(const __half* __restrict__ x, __half* __restrict__ y, int lines, int n, int k,
        int vectors, int64_t step, int64_t line_x, int64_t line_y, int64_t sample_x, int64_t sample_y) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x, line = id / vectors;
    if (line >= lines) return;
    x += blockIdx.y * sample_x + line * line_x + id % vectors * 8;
    y += blockIdx.y * sample_y + line * line_y + id % vectors * 8;
    const auto read = [&](int i) { return *reinterpret_cast<const uint4*>(x + i * step); };
    const float scale = 1.f / k;
    float s[8] = {};
    const auto write = [&](int i) {
        uint4 v;
        __half2* pairs = reinterpret_cast<__half2*>(&v);
        #pragma unroll
        for (int c = 0; c < 4; ++c) pairs[c] = __floats2half2_rn(s[2 * c] * scale, s[2 * c + 1] * scale);
        *reinterpret_cast<uint4*>(y + i * step) = v;
    };
    constexpr int AHEAD = 8;
    int i = 0;
    for (; i + AHEAD <= k; i += AHEAD) {
        uint4 v[AHEAD];
        #pragma unroll
        for (int a = 0; a < AHEAD; ++a) v[a] = read(i + a);
        #pragma unroll
        for (int a = 0; a < AHEAD; ++a) add(s, v[a], 1.f);
    }
    for (; i < k; ++i) add(s, read(i), 1.f);
    write(0);
    for (; i + AHEAD <= n; i += AHEAD) {
        uint4 v[AHEAD], old[AHEAD];
        #pragma unroll
        for (int a = 0; a < AHEAD; ++a) {
            v[a] = read(i + a);
            old[a] = read(i + a - k);
        }
        #pragma unroll
        for (int a = 0; a < AHEAD; ++a) {
            add(s, v[a], 1.f);
            add(s, old[a], -1.f);
            write(i + a - k + 1);
        }
    }
    for (; i < n; ++i) {
        add(s, read(i), 1.f);
        add(s, read(i - k), -1.f);
        write(i - k + 1);
    }
}

// Multiply by the learned local scores with the same centered edge replication as PyTorch's pad.
extern "C" __global__ void scale_replicate(
    __half2* __restrict__ x, const __half2* __restrict__ scores,
    int h, int w, int oh, int ow, int channels, int64_t count) {
    const int py = (h - oh) / 2, px = (w - ow) / 2;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (int64_t)gridDim.x * blockDim.x) {
        const int64_t pixel = i / channels;
        const int col = pixel % w, row = pixel / w % h;
        const int sx = max(0, min(col - px, ow - 1)), sy = max(0, min(row - py, oh - 1));
        const int64_t base = (pixel / ((int64_t)h * w) * oh + sy) * ow + sx;
        x[i] = __hmul2_rn(x[i], scores[base * channels + i % channels]);
    }
}
