// Depthwise convolutions of channels-last fp16, sums in fp32: y = act((conv(x, w) + bias) * scale + shift (+ res)) * gain + offset.
#include <cuda_fp16.h>

#include "act.h"

struct Dw {  // more than 128 bytes cost registers: 7 x 7 taps got 12 % slower
    const __half *x, *w, *bias;  // x [N, H, W, C] with ldx halfs from pixel to pixel, w [R, S, C], bias [C] or null
    const float *scale, *shift;  // [C] or null
    __half* y;                   // [N, P, Q, C] with ldy halfs from pixel to pixel
    const __half* res;           // laid out as y, or null
    int N, H, W, C, P, Q, R, S;
    short sh, sw, dh, dw;
    int ph, pw, ldx, ldy, act;
    unsigned threads;
    float gain, offset;
};

// A thread computes 4 channels.
DEVICE uint2 load(const __half* p) { return __ldg(reinterpret_cast<const uint2*>(p)); }
DEVICE void to_float(uint2 v, float* f) {
    const float2 a = __half22float2(reinterpret_cast<const __half2&>(v.x)), b = __half22float2(reinterpret_cast<const __half2&>(v.y));
    f[0] = a.x, f[1] = a.y, f[2] = b.x, f[3] = b.y;
}

constexpr int LEAKY = 11;  // an activation besides those of act.h: the leaky relu of slope `gain`

// Finishes and stores the sums of the channels from c on, of T outputs `step` halfs apart (the first `count` exist). It branches on
// the activation once, not per output: with 16 outputs per thread that is a quarter of a 7 x 7 kernel's time. More: takes a residual and
// `LEAKY` too, which would cost the plain 3 x 3 kernels 12 %.
template <bool More, int T>
DEVICE void finish(Dw const& a, int c, float (&sum)[T][4], __half* y, long long step, int count) {
    float scale[4], add[4];  // (sum + bias) * scale + shift = sum * scale + add
    to_float(a.bias ? load(a.bias + c) : uint2{}, add);
#pragma unroll
    for (int k = 0; k < 4; ++k) scale[k] = a.scale ? a.scale[c + k] : 1.f, add[k] = fmaf(add[k], scale[k], a.shift ? a.shift[c + k] : 0.f);
    if (More && a.res) {  // not in the loop below: there it cost the others 20 %
#pragma unroll
        for (int o = 0; o < T; ++o) {
            if (o >= count) break;
            float r[4];
            to_float(load(a.res + (y - a.y) + o * step + c), r);
#pragma unroll
            for (int k = 0; k < 4; ++k) sum[o][k] = fmaf(sum[o][k], scale[k], add[k]) + r[k];
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) scale[k] = 1.f, add[k] = 0.f;
    }
    const bool leaky = More && a.act == LEAKY;
    auto store = [&](auto act) {
#pragma unroll
        for (int o = 0; o < T; ++o) {
            if (o >= count) return;
            float(&v)[4] = sum[o];
#pragma unroll
            for (int k = 0; k < 4; ++k) v[k] = fmaf(v[k], scale[k], add[k]);
            act(v);
            __align__(8) __half h[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) h[k] = __float2half(fmaf(v[k], leaky && v[k] > 0 ? 1.f : a.gain, a.offset));
            *reinterpret_cast<uint2*>(y + o * step + c) = *reinterpret_cast<const uint2*>(h);
        }
    };
    switch (leaky ? 0 : a.act) {
        case 0: return store([](float (&)[4]) {});
        case 1: return store([](float (&v)[4]) { activate(v, 1); });
        case 3: return store([](float (&v)[4]) { activate(v, 3); });
        case 4: return store([](float (&v)[4]) { activate(v, 4); });
        case 5: return store([](float (&v)[4]) { activate(v, 5); });
        default: return store([&](float (&v)[4]) { activate(v, a.act); });
    }
}

// K x K taps, unrolled. A thread computes Rows x Cols neighbouring outputs, so it loads the inputs they share once. It loads the
// next row's inputs and weights while it adds up a row.
template <int K, int StrideH, int StrideW, int Rows, int Cols, bool More>
DEVICE void square(Dw const& a) {
    constexpr int Wide = (Cols - 1) * StrideW + K, High = (Rows - 1) * StrideH + K;
    constexpr bool Ahead = Rows == 1 || K < 7;  // the weights: no registers left for them with 2 x 8 outputs of 7 x 7 taps
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.threads) return;
    const unsigned groups = a.C / 4, qt = (a.Q + Cols - 1) / Cols, pt = (a.P + Rows - 1) / Rows, t = i / groups, u = t / qt;
    const int c = (i - t * groups) * 4, q = (t - u * qt) * Cols, p = u % pt * Rows, n = u / pt;
    float sum[Rows][Cols][4] = {};
    uint2 x[Wide], w[K];
    auto fetch = [&](int r) {
        const int h = p * StrideH - a.ph + r;
        const bool in = unsigned(h) < unsigned(a.H);
        const __half* row = a.x + ((long long)n * a.H + (in ? h : 0)) * a.W * a.ldx + c;
#pragma unroll
        for (int s = 0; s < Wide; ++s) {
            const int v = q * StrideW - a.pw + s;
            x[s] = in && unsigned(v) < unsigned(a.W) ? load(row + (long long)v * a.ldx) : uint2{};
        }
        if (Ahead && r < K)
#pragma unroll
            for (int s = 0; s < K; ++s) w[s] = load(a.w + (r * K + s) * a.C + c);
    };
    fetch(0);
#pragma unroll
    for (int r = 0; r < High; ++r) {
        float f[Wide][4], g[K][4];
#pragma unroll
        for (int s = 0; s < Wide; ++s) to_float(x[s], f[s]);
#pragma unroll
        for (int s = 0; s < K && Ahead; ++s) to_float(w[s], g[s]);
        if (r + 1 < High) fetch(r + 1);
#pragma unroll
        for (int j = 0; j < Rows; ++j) {
            const int tap = r - j * StrideH;
            if (tap < 0 || tap >= K) continue;
#pragma unroll
            for (int s = 0; s < K; ++s) {
                if (j || !Ahead) to_float(load(a.w + (tap * K + s) * a.C + c), g[s]);
#pragma unroll
                for (int o = 0; o < Cols; ++o)
#pragma unroll
                    for (int k = 0; k < 4; ++k) sum[j][o][k] += f[o * StrideW + s][k] * g[s][k];
            }
        }
    }
#pragma unroll
    for (int j = 0; j < Rows; ++j)
        if (!j || p + j < a.P) finish<More>(a, c, sum[j], a.y + (((long long)n * a.P + p + j) * a.Q + q) * a.ldy, a.ldy, a.Q - q);
}
#define SQUARE(K, SH, SW, ROWS, COLS) \
    extern "C" __global__ void __launch_bounds__(128) dw_k##K##_s##SH##x##SW##_##ROWS##x##COLS(Dw const a) { square<K, SH, SW, ROWS, COLS, false>(a); }
#define MORE(K, SH, SW, COLS) \
    extern "C" __global__ void __launch_bounds__(128) dw_k##K##_s##SH##x##SW##_1x##COLS##_more(Dw const a) { square<K, SH, SW, 1, COLS, true>(a); }
SQUARE(3, 1, 1, 1, 8)
SQUARE(3, 2, 2, 1, 4)
SQUARE(3, 2, 1, 1, 8)
SQUARE(3, 1, 2, 2, 2)
SQUARE(5, 1, 1, 1, 2)
SQUARE(5, 1, 1, 2, 8)
SQUARE(5, 2, 2, 1, 4)
SQUARE(5, 2, 1, 1, 8)
SQUARE(7, 1, 1, 1, 8)
SQUARE(7, 1, 1, 2, 8)
MORE(3, 1, 1, 8)
MORE(3, 2, 2, 4)
MORE(5, 1, 1, 2)
MORE(7, 1, 1, 8)

// K x K taps, stride 1, from a shared-memory tile: a block computes 16 channels of 16 x 16 outputs and loads their
// (15 + K) x (15 + K) inputs once; a thread computes 4 channels of 8 outputs in a row.
template <int K>
DEVICE void tiled(Dw const& a) {
    constexpr int Side = 16, Cols = 8, Wide = Side + K - 1;
    // tile[(row * Wide + column) * 4 + g + row * 4]: 4 channels each. The 4 spare uint2 start consecutive rows 8 or 24 banks
    // apart, so half a warp (4 rows x 4 channel groups) reads 32 distinct banks
    constexpr int Pitch = Wide * 4 + 4;
    __shared__ uint2 tile[Wide * Pitch];
    const int down = (a.P + Side - 1) / Side, n = blockIdx.z / down, p0 = blockIdx.z % down * Side, q0 = blockIdx.y * Side;
    const int c0 = blockIdx.x * 16, h0 = p0 - a.ph, w0 = q0 - a.pw;  // the blocks of a cache line's channels run together
    for (int i = threadIdx.x; i < Wide * Wide * 4; i += blockDim.x) {
        const int row = (i >> 2) / Wide, column = (i >> 2) % Wide, g = i & 3, h = h0 + row, w = w0 + column, c = c0 + 4 * g;
        const bool in = unsigned(h) < unsigned(a.H) && unsigned(w) < unsigned(a.W) && c < a.C;
        tile[row * Pitch + column * 4 + g] = in ? load(a.x + (((long long)n * a.H + h) * a.W + w) * a.ldx + c) : uint2{};
    }
    __syncthreads();
    const int g = threadIdx.x & 3, c = c0 + 4 * g, row = threadIdx.x >> 2 & 15, column = (threadIdx.x >> 6) * Cols;
    const int p = p0 + row, q = q0 + column;
    if (c >= a.C || p >= a.P || q >= a.Q) return;
    float sum[Cols][4] = {};
    for (int r = 0; r < K; ++r) {
        float w[K][4];
#pragma unroll
        for (int s = 0; s < K; ++s) to_float(load(a.w + (r * K + s) * a.C + c), w[s]);
#pragma unroll
        for (int l = 0; l < Cols - 1 + K; ++l) {
            float f[4];
            to_float(tile[(row + r) * Pitch + (column + l) * 4 + g], f);
#pragma unroll
            for (int o = 0; o < Cols; ++o)
                if (l - o >= 0 && l - o < K)
#pragma unroll
                    for (int k = 0; k < 4; ++k) sum[o][k] += f[k] * w[l - o][k];
        }
    }
    finish<true>(a, c, sum, a.y + (((long long)n * a.P + p) * a.Q + q) * a.ldy, a.ldy, a.Q - q);
}
extern "C" __global__ void __launch_bounds__(128) dw_tile5(Dw const a) { tiled<5>(a); }
extern "C" __global__ void __launch_bounds__(128) dw_tile7(Dw const a) { tiled<7>(a); }
extern "C" __global__ void __launch_bounds__(128) dw_tile9(Dw const a) { tiled<9>(a); }
extern "C" __global__ void __launch_bounds__(128) dw_tile15(Dw const a) { tiled<15>(a); }

// Any taps, strides and dilation. A thread computes 4 channels of T outputs in a row or (Down) a column, one dilation apart, whose
// inputs overlap: T > 1 needs stride 1 in that direction. It loads four inputs and weights ahead.
template <int T, bool Down>
DEVICE void any(Dw const& a) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.threads) return;
    const int step = T == 1 ? 1 : Down ? a.dh : a.dw, size = Down ? a.P : a.Q;  // outputs: at + o * step
    const unsigned starts = (size + T * step - 1) / (T * step) * step, qt = Down ? a.Q : starts, pt = Down ? starts : a.P;
    const unsigned groups = a.C / 4, t = i / groups, u = t / qt, start = Down ? u % pt : t - u * qt;
    const int at = start / step * T * step + start % step, count = (size - at + step - 1) / step;
    if (at >= size) return;
    const int c = (i - t * groups) * 4, q = Down ? t - u * qt : at, p = Down ? at : u % pt, n = u / pt;
    const int across = Down ? a.S : a.R, along = Down ? a.R : a.S, inputs = along + T - 1;
    const int h0 = p * a.sh - a.ph, w0 = q * a.sw - a.pw;
    float sum[T][4] = {};
    for (int r = 0; r < across; ++r) {
        uint2 x[4], w[4];
        auto fetch = [&](int l) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int tap = l + j, h = h0 + (Down ? tap : r) * a.dh, v = w0 + (Down ? r : tap) * a.dw;
                const bool in = tap < inputs && unsigned(h) < unsigned(a.H) && unsigned(v) < unsigned(a.W);
                x[j] = in ? load(a.x + (((long long)n * a.H + h) * a.W + v) * a.ldx + c) : uint2{};
                w[j] = tap < along ? load(a.w + (long long)(Down ? tap * a.S + r : r * a.S + tap) * a.C + c) : uint2{};
            }
        };
        fetch(0);
        float taps[T][4] = {};  // of the last T taps: output o adds input l times tap l - o
        for (int l = 0; l < inputs; l += 4) {
            const uint2 xs[4] = {x[0], x[1], x[2], x[3]}, ws[4] = {w[0], w[1], w[2], w[3]};
            if (l + 4 < inputs) fetch(l + 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float f[4], g[4];
                to_float(xs[j], f), to_float(ws[j], g);
#pragma unroll
                for (int o = T - 1; o >= 0; --o)
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        taps[o][k] = o ? taps[o - 1][k] : g[k];
                        sum[o][k] += f[k] * taps[o][k];
                    }
            }
        }
    }
    finish<true>(a, c, sum, a.y + (((long long)n * a.P + p) * a.Q + q) * a.ldy, (long long)step * (Down ? a.Q * a.ldy : a.ldy), count);
}
extern "C" __global__ void __launch_bounds__(128) dw_any(Dw const a) { any<1, false>(a); }
extern "C" __global__ void __launch_bounds__(128) dw_any_row4(Dw const a) { any<4, false>(a); }
extern "C" __global__ void __launch_bounds__(128) dw_any_row8(Dw const a) { any<8, false>(a); }
extern "C" __global__ void __launch_bounds__(128) dw_any_column(Dw const a) { any<4, true>(a); }
