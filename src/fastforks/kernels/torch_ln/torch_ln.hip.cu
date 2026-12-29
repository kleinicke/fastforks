// The kernels of `torch_ln.cu` for AMD GPUs, with the same statistics and less code: after every launch it comes from memory again, at
// about 1 KB/us (`hip/fused_conv.h`). Row numbers of 32 bits, no window arithmetic where there are none, sums over the lanes without
// shared memory: a residual and norm of 197 x 384 7.5 -> 6.1 us. Loops over the vectors are smaller still, but slower.
#include "wmma.h"

__device__ __forceinline__ float wide(__half x) { return __half2float(x); }

typedef unsigned Four __attribute__((ext_vector_type(4)));
static __device__ __align__(16) const Four none[2] = {};

template <typename T, int W> struct Vec;  // W values as they are loaded, and in fp32
template <> struct Vec<__half, 8> { typedef _Float16 V __attribute__((ext_vector_type(8), aligned(16))); };
template <> struct Vec<__half, 4> { typedef _Float16 V __attribute__((ext_vector_type(4), aligned(8))); };
template <> struct Vec<float, 8> { typedef float V __attribute__((ext_vector_type(8), aligned(16))); };
template <> struct Vec<float, 4> { typedef float V __attribute__((ext_vector_type(4), aligned(16))); };

// The windows of a [B, H, W] token map zero-padded to multiples of `ws` and rolled by (-shift, -shift).
struct Windows { int H, W, ws, shift; };
enum Layout { ROWS, ADD_WINDOWS, TO_WINDOWS };  // ADD_WINDOWS: `r` is in window order; TO_WINDOWS: `y` is

// The window row of token row `row`.
__device__ __forceinline__ unsigned window_row(unsigned row, Windows m) {
    if (m.H == 1 && m.ws == m.W) return row;  // no windows
    const unsigned hw = m.H * m.W, b = row / hw, i = row - b * hw, nh = unsigned(m.H + m.ws - 1) / m.ws, nw = unsigned(m.W + m.ws - 1) / m.ws;
    unsigned y = i / m.W, x = i - y * m.W;
    y += y >= m.shift ? -m.shift : nh * m.ws - m.shift;
    x += x >= m.shift ? -m.shift : nw * m.ws - m.shift;
    const unsigned wy = y / m.ws, wx = x / m.ws;
    return (((b * nh + wy) * nw + wx) * m.ws + y - wy * m.ws) * m.ws + x - wx * m.ws;
}

// The token row of window row `row`; -1: padding.
__device__ __forceinline__ int token_row(unsigned row, Windows m) {
    const unsigned nh = unsigned(m.H + m.ws - 1) / m.ws, nw = unsigned(m.W + m.ws - 1) / m.ws, n = m.ws * m.ws, windows = nh * nw;
    const unsigned at = row / n, b = at / windows, win = at - b * windows, t = row - at * n, wy = win / nw, ty = t / m.ws;
    int y = wy * m.ws + ty + m.shift, x = (win - wy * nw) * m.ws + t - ty * m.ws + m.shift;
    if (y >= int(nh * m.ws)) y -= nh * m.ws;
    if (x >= int(nw * m.ws)) x -= nw * m.ws;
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

// The sum over the G lanes that hold a row.
template <int G>
DEVICE float over_lanes(float v) {
    const int d = __float_as_int(v);
    v += __int_as_float(__builtin_amdgcn_update_dpp(d, d, 0x161, 15, 15, true));  // row_xmask:1, the lane's neighbour
    const int e = __float_as_int(v);
    v += __int_as_float(__builtin_amdgcn_update_dpp(e, e, 0x162, 15, 15, true));
    const int f = __float_as_int(v);
    v += __int_as_float(__builtin_amdgcn_update_dpp(f, f, 0x164, 15, 15, true));
    if (G >= 16) {
        const int g = __float_as_int(v);
        v += __int_as_float(__builtin_amdgcn_update_dpp(g, g, 0x168, 15, 15, true));
    }
    return G == 32 ? v + opposite(v) : v;
}
template <int K, class V>
DEVICE void turn(V (&v)[K]) {  // the next vector first
    const V first = v[0];
#pragma unroll
    for (int k = 1; k < K; ++k) v[k - 1] = v[k];
    v[K - 1] = first;
}

// mode 0: LayerNorm; 1: Restormer's bias-free one (divides by the deviation, keeps the mean); 2: RMSNorm.
// FULL: C = out = W K G, known at compile time. Loads stay together, with no branch between them: one round trip.
template <typename T, int W, int K, int G, Layout L, bool FULL = false>
DEVICE void norm(const T* x, const T* r, const T* w, const T* b, T* s, T* y, long long rows, int C, int out, float eps, int mode, Windows m = {}) {
    typedef typename Vec<T, W>::V V;
    typedef float F __attribute__((ext_vector_type(W)));
    if (FULL) C = out = W * K * G;
    const int lane = threadIdx.x % G;
    const unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / G;
    if (row >= rows) return;
    const int from = L == TO_WINDOWS ? token_row(row, m) : int(row);
    auto load = [&](V(&v)[K], const T* p, bool some) {
        p += lane * W;
#pragma unroll
        for (int k = 0; k < K; ++k)
            v[k] = *reinterpret_cast<GLOBAL V*>((uintptr_t)(some && (lane + G * k) * W < C ? p + G * k * W : reinterpret_cast<const T*>(none)));
    };
    auto store = [&](T* p, V v) { *reinterpret_cast<__attribute__((address_space(1))) V*>((uintptr_t)p) = v; };
    V q[K], other[K] = {}, gain[K], bias[K];
    load(q, x + (long long)from * C, from >= 0);
    if (L == ADD_WINDOWS) load(other, r + (long long)window_row(row, m) * C, true);
    load(gain, w, w), load(bias, b, b);
    constexpr bool FP32 = sizeof(T) == 4;
    float sum = 0.f, square = 0.f, rest = 0.f;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        if (L == ADD_WINDOWS) {
            q[0] = __builtin_convertvector(__builtin_convertvector(q[0], F) + __builtin_convertvector(other[0], F), V);
            const int i = (lane + G * k) * W;
            if (i < C) store(s + (long long)row * C + i, q[0]);
            turn(other);
        }
        const F v = __builtin_convertvector(q[0], F);
#pragma unroll
        for (int e = 0; e < W; ++e) sum += v[e];
        turn(q);
    }
    const float count = 1.f / C, mean = mode == 2 ? 0.f : over_lanes<G>(sum) * count;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const F d = __builtin_convertvector(q[0], F) - mean;
        float part = 0.f, dev = 0.f;
#pragma unroll
        for (int e = 0; e < W; ++e) {
            part += d[e] * d[e];
            if (FP32) dev += d[e];
        }
        const bool some = (lane + G * k) * W < C;
        square += some ? part : 0.f, rest += some ? dev : 0.f;
        turn(q);
    }
    square = over_lanes<G>(square);
    const float off = FP32 && mode == 0 ? over_lanes<G>(rest) * count : 0.f;
    const float scale = rsqrtf(square * count - off * off + eps), centre = mode == 1 ? 0.f : mean;
    T* yr = y + (long long)row * out + lane * W;
#pragma unroll
    for (int k = 0; k < K; ++k, yr += G * W) {
        const F g = w ? __builtin_convertvector(gain[0], F) : F(1.f);
        const F v = (__builtin_convertvector(q[0], F) - centre - off) * scale * g + __builtin_convertvector(bias[0], F);
        const int i = (lane + G * k) * W;
        if (i < out) store(yr, i < C && from >= 0 ? __builtin_convertvector(v, V) : V{});
        turn(q), turn(gain), turn(bias);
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
