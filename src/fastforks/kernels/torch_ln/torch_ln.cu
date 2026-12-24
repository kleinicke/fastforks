// LayerNorm / RMSNorm over the last dim of fp16 or fp32 rows with fp32 statistics: one read and one write of the map.
// G lanes hold a row in registers, K vectors of W values each: its mean, then the variance about the mean (fp32 rows:
// and the mean's own rounding error, the deviations' mean).
// Optionally the residual add before the norm, zero columns after the row, and Swin's / Hiera's window layouts.
#include <cuda_fp16.h>

template <typename T, int W> struct Vec;
template <> struct Vec<__half, 8> { typedef uint4 Word; };
template <> struct Vec<__half, 4> { typedef uint2 Word; };
template <> struct Vec<float, 8> { struct Word { float4 lo, hi; }; };
template <> struct Vec<float, 4> { typedef float4 Word; };

__device__ __forceinline__ float wide(__half x) { return __half2float(x); }
__device__ __forceinline__ float wide(float x) { return x; }
__device__ __forceinline__ void narrow(__half& y, float x) { y = __float2half_rn(x); }
__device__ __forceinline__ void narrow(float& y, float x) { y = x; }

// The windows of a [B, H, W] token map zero-padded to multiples of `ws` and rolled by (-shift, -shift).
struct Windows { int H, W, ws, shift; };
enum Layout { ROWS, ADD_WINDOWS, TO_WINDOWS };  // ADD_WINDOWS: `r` is in window order; TO_WINDOWS: `y` is

// The window row of token row `row`.
__device__ __forceinline__ long long window_row(long long row, Windows m) {
    const long long hw = (long long)m.H * m.W, b = row / hw;
    const int i = int(row - b * hw), nh = (m.H + m.ws - 1) / m.ws, nw = (m.W + m.ws - 1) / m.ws;
    int y = i / m.W, x = i - y * m.W;
    y += y >= m.shift ? -m.shift : nh * m.ws - m.shift;
    x += x >= m.shift ? -m.shift : nw * m.ws - m.shift;
    return (((b * nh + y / m.ws) * nw + x / m.ws) * m.ws + y % m.ws) * m.ws + x % m.ws;
}

// The token row of window row `row`; -1: padding.
__device__ __forceinline__ long long token_row(long long row, Windows m) {
    const int nh = (m.H + m.ws - 1) / m.ws, nw = (m.W + m.ws - 1) / m.ws, n = m.ws * m.ws;
    const long long per = (long long)nh * nw * n, b = row / per;
    const int i = int(row - b * per), win = i / n, t = i - win * n;
    int y = win / nw * m.ws + t / m.ws + m.shift, x = win % nw * m.ws + t % m.ws + m.shift;
    if (y >= nh * m.ws) y -= nh * m.ws;
    if (x >= nw * m.ws) x -= nw * m.ws;
    return y < m.H && x < m.W ? (b * m.H + y) * m.W + x : -1;
}

// ConvNeXt V2's response norm y = x * s + b with s = 1 + w * g / (mean(g) + eps) and g the channels' norms over all rows.
// First the sums of squares of every 256 rows: a warp takes 8 channels, a lane 8 rows.
extern "C" __global__ void __launch_bounds__(128) grn_squares(const __half* __restrict__ x, float* __restrict__ y, long long rows, int C) {
    const int c = blockIdx.x * 32 + threadIdx.x / 32 * 8;
    if (c >= C) return;
    float sum[8] = {};
    const long long from = blockIdx.y * 256ll + threadIdx.x % 32 * 8;
    for (long long r = from; r < from + 8 && r < rows; ++r) {
        const uint4 q = *reinterpret_cast<const uint4*>(x + r * C + c);
#pragma unroll
        for (int k = 0; k < 8; ++k) sum[k] += wide(reinterpret_cast<const __half*>(&q)[k]) * wide(reinterpret_cast<const __half*>(&q)[k]);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
#pragma unroll
        for (int o = 16; o; o /= 2) sum[k] += __shfl_xor_sync(~0u, sum[k], o);
        if (threadIdx.x % 32 == 0) y[(long long)blockIdx.y * C + c + k] = sum[k];
    }
}
// Then the factors s, in one block.
extern "C" __global__ void __launch_bounds__(128) grn_scale(const float* __restrict__ squares, const __half* __restrict__ w, float* s,
                                                            int parts, int C, float eps) {
    __shared__ float sums[4];
    float sum = 0.f;
    for (int c = threadIdx.x; c < C; c += 128) {
        float g = 0.f;
        for (int p = 0; p < parts; ++p) g += squares[(long long)p * C + c];
        sum += s[c] = sqrtf(g);
    }
#pragma unroll
    for (int o = 16; o; o /= 2) sum += __shfl_xor_sync(~0u, sum, o);
    if (threadIdx.x % 32 == 0) sums[threadIdx.x / 32] = sum;
    __syncthreads();
    const float scale = 1.f / ((sums[0] + sums[1] + sums[2] + sums[3]) / C + eps);
    for (int c = threadIdx.x; c < C; c += 128) s[c] = fmaf(wide(w[c]), s[c] * scale, 1.f);
}

// mode 0: LayerNorm; 1: Restormer's bias-free one (divides by the deviation, keeps the mean); 2: RMSNorm.
// FULL: C = out = W K G, known at compile time. Loads stay together, with no branch between them: one round trip.
template <typename T, int W, int K, int G, Layout L, bool FULL = false>
__device__ __forceinline__ void norm(const T* __restrict__ x, const T* __restrict__ r, const T* __restrict__ w,
                                     const T* __restrict__ b, T* __restrict__ s, T* __restrict__ y, long long rows, int C,
                                     int out, float eps, int mode, Windows m = {}) {
    typedef typename Vec<T, W>::Word Word;
    if (FULL) C = out = W * K * G;
    const int lane = threadIdx.x % G;
    const long long row = (blockIdx.x * (long long)blockDim.x + threadIdx.x) / G;
    if (row >= rows) return;
    const long long from = L == TO_WINDOWS ? token_row(row, m) : row;
    const Word* xr = reinterpret_cast<const Word*>(x + from * C);
    Word q[K];
    T* t = reinterpret_cast<T*>(q);  // the lane's values
#pragma unroll
    for (int k = 0; k < K; ++k) q[k] = (lane + G * k) * W < C && from >= 0 ? xr[lane + G * k] : Word{};
    if (L == ADD_WINDOWS) {
        const Word* rr = reinterpret_cast<const Word*>(r + window_row(row, m) * C);
        Word p[K];
#pragma unroll
        for (int k = 0; k < K; ++k) p[k] = (lane + G * k) * W < C ? rr[lane + G * k] : Word{};
#pragma unroll
        for (int e = 0; e < K * W; ++e) narrow(t[e], wide(t[e]) + wide(reinterpret_cast<const T*>(p)[e]));
#pragma unroll
        for (int k = 0; k < K; ++k)
            if ((lane + G * k) * W < C) reinterpret_cast<Word*>(s + row * C)[lane + G * k] = q[k];
    }
    constexpr bool FP32 = sizeof(T) == 4;
    float sum = 0.f, square = 0.f, rest = 0.f;
#pragma unroll
    for (int e = 0; e < K * W; ++e) sum += wide(t[e]);
#pragma unroll
    for (int o = G / 2; o; o /= 2) sum += __shfl_xor_sync(~0u, sum, o);
    const float count = 1.f / C, mean = mode == 2 ? 0.f : sum * count;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        float part = 0.f, dev = 0.f;
#pragma unroll
        for (int e = k * W; e < k * W + W; ++e) {
            const float d = wide(t[e]) - mean;
            part += d * d;
            if (FP32) dev += d;
        }
        if ((lane + G * k) * W < C) square += part, rest += dev;
    }
#pragma unroll
    for (int o = G / 2; o; o /= 2) {
        square += __shfl_xor_sync(~0u, square, o);
        if (FP32) rest += __shfl_xor_sync(~0u, rest, o);
    }
    const float off = FP32 && mode == 0 ? rest * count : 0.f;
    const float scale = rsqrtf(square * count - off * off + eps), centre = mode == 1 ? 0.f : mean;
    Word g[K], a[K];
    T *gt = reinterpret_cast<T*>(g), *at = reinterpret_cast<T*>(a);
#pragma unroll
    for (int e = 0; e < K * W; ++e) narrow(gt[e], 1.f), narrow(at[e], 0.f);
    if (w)
#pragma unroll
        for (int k = 0; k < K; ++k)
            if ((lane + G * k) * W < C) g[k] = reinterpret_cast<const Word*>(w)[lane + G * k];
    if (b)
#pragma unroll
        for (int k = 0; k < K; ++k)
            if ((lane + G * k) * W < C) a[k] = reinterpret_cast<const Word*>(b)[lane + G * k];
#pragma unroll
    for (int e = 0; e < K * W; ++e) narrow(t[e], (wide(t[e]) - centre - off) * scale * wide(gt[e]) + wide(at[e]));
    Word* yr = reinterpret_cast<Word*>(y + row * out);
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const int i = lane + G * k;
        if (i * W < out) yr[i] = i * W < C && from >= 0 ? q[k] : Word{};
    }
}

#define NORM(T, N, W, K, G, FULL)                                                                                     \
    extern "C" __global__ void __launch_bounds__(128) ln_##N##W##_k##K##_g##G(                                        \
        const T* x, const T* r, const T* w, const T* b, T* s, T* y, long long rows, int C, int out, float eps,        \
        int mode) {                                                                                                   \
        norm<T, W, K, G, ROWS, FULL>(x, r, w, b, s, y, rows, C, out, eps, mode);                                      \
    }
#define WINDOWS(N, LAYOUT, W, K, G)                                                                                   \
    extern "C" __global__ void __launch_bounds__(128) ln_##N##W##_k##K##_g##G(                                        \
        const __half* x, const __half* r, const __half* w, const __half* b, __half* s, __half* y, long long rows,     \
        int C, int out, float eps, int mode, int H, int width, int ws, int shift) {                                   \
        norm<__half, W, K, G, LAYOUT>(x, r, w, b, s, y, rows, C, out, eps, mode, {H, width, ws, shift});              \
    }
#define MAPS(W, K, G) NORM(__half, h, W, K, G, false) NORM(float, f, W, K, G, false)
#define WINDOWED(W, K, G) WINDOWS(add_, ADD_WINDOWS, W, K, G) WINDOWS(to_, TO_WINDOWS, W, K, G)
// Rows of 4 mod 8 fp16 values are read as 4-value vectors.
#define SHAPE(K, G) MAPS(4, K, G) MAPS(8, K, G) WINDOWED(4, K, G) WINDOWED(8, K, G) NORM(__half, full, 8, K, G, true)

// `SHAPES` in __init__.py
SHAPE(1, 8) SHAPE(2, 8) SHAPE(3, 8) SHAPE(1, 32) SHAPE(3, 16) SHAPE(2, 32) SHAPE(3, 32)
SHAPE(4, 32) SHAPE(5, 32) SHAPE(6, 32) SHAPE(8, 32) SHAPE(16, 32)
