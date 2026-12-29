// The kernels of `dw_conv.cu` for AMD GPUs: the same sums in the same order, as loops. After every launch a kernel's code comes from
// memory again, at about 1 KB/us (`hip/fused_conv.h`), and unrolled these had 13 to 105 KB. A loop over values in registers takes
// the first and shifts the others down.
#include <cuda_fp16.h>

#include "act.h"

struct Dw {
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
#define KEEP_LOOP _Pragma("clang loop unroll(disable)")

typedef _Float16 Half4 __attribute__((ext_vector_type(4)));  // a thread computes 4 channels
typedef float Float4 __attribute__((ext_vector_type(4)));
static __constant__ const Half4 zeros = {};
DEVICE Half4 load(const __half* p) { return *reinterpret_cast<__attribute__((address_space(1))) const Half4*>((uintptr_t)p); }
DEVICE Float4 to_float(Half4 v) { return __builtin_convertvector(v, Float4); }
DEVICE Float4 load4(const float* p) { return Float4{p[0], p[1], p[2], p[3]}; }

constexpr int LEAKY = 11;  // an activation besides those of act.h: the leaky relu of slope `gain`

// Finishes and stores the sums of the channels from c on, of T outputs `step` halfs apart (the first `count` exist).
// More: takes a residual and `LEAKY` too.
template <bool More, int T>
DEVICE void finish(Dw const& a, int c, Float4 (&sum)[T], __half* y, long long step, int count) {
    Float4 scale = a.scale ? load4(a.scale + c) : Float4(1.f), add = a.bias ? to_float(load(a.bias + c)) : Float4(0.f);
    add = add * scale + (a.shift ? load4(a.shift + c) : Float4(0.f));
    Half4 res[T] = {};
    if (More && a.res)
#pragma unroll
        for (int o = 0; o < T; ++o) res[o] = load(a.res + (y - a.y) + (o < count ? o : 0) * step + c);
    const bool leaky = More && a.act == LEAKY;
    auto store = [&](auto act) {
        __half* to = y + c;
        KEEP_LOOP
        for (int o = 0; o < T; ++o, to += step) {
            Float4 f = sum[0] * scale + add;
            if (More) f += to_float(res[0]);
            float v[4] = {f.x, f.y, f.z, f.w};
            act(v);
#pragma unroll
            for (int k = 0; k < 4; ++k) v[k] = v[k] * (leaky && v[k] > 0 ? 1.f : a.gain) + a.offset;
            if (o < count) *reinterpret_cast<__attribute__((address_space(1))) Half4*>((uintptr_t)to) = __builtin_convertvector((Float4{v[0], v[1], v[2], v[3]}), Half4);
#pragma unroll
            for (int l = 1; l < T; ++l) {
                sum[l - 1] = sum[l];
                if (More) res[l - 1] = res[l];
            }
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

// K x K taps. A thread computes Rows x Cols neighbouring outputs, so it loads the inputs they share once. It loads the next row's
// inputs and weights while it adds up a row. The second row of outputs is one tap behind the first.
template <int K, int StrideH, int StrideW, int Rows, int Cols, bool More>
DEVICE void square(Dw const& a) {
    static_assert(Rows == 1 || StrideH == 1, "the weights of a row move on to the next");
    constexpr int Wide = (Cols - 1) * StrideW + K, High = Rows - 1 + K;
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.threads) return;
    const unsigned groups = a.C / 4, qt = (a.Q + Cols - 1) / Cols, pt = (a.P + Rows - 1) / Rows, t = i / groups, u = t / qt;
    const int c = (i - t * groups) * 4, q = (t - u * qt) * Cols, p = u % pt * Rows, n = u / pt;
    Float4 sum[Rows][Cols] = {}, g[Rows][K] = {};
    Half4 x[Wide], w[K];
    const __half* row = a.x + (((long long)n * a.H + p * StrideH - a.ph) * a.W + q * StrideW - a.pw) * a.ldx + c;
    const __half* taps = a.w + c;
    auto fetch = [&](int r) {
        const bool in = unsigned(p * StrideH - a.ph + r) < unsigned(a.H);
        const __half* at = row;
#pragma unroll
        for (int s = 0; s < Wide; ++s, at += a.ldx) x[s] = load(in && unsigned(q * StrideW - a.pw + s) < unsigned(a.W) ? at : reinterpret_cast<const __half*>(&zeros));
        row += (long long)a.W * a.ldx;
#pragma unroll
        for (int s = 0; s < K; ++s) w[s] = r < K ? load(taps) : Half4{}, taps += r < K ? a.C : 0;
    };
    fetch(0);
    KEEP_LOOP
    for (int r = 0; r < High; ++r) {
        Float4 f[Wide];
#pragma unroll
        for (int s = 0; s < Wide; ++s) f[s] = to_float(x[s]);
#pragma unroll
        for (int s = 0; s < K; ++s) {
            if (Rows == 2) g[Rows - 1][s] = g[0][s];
            g[0][s] = to_float(w[s]);
        }
        if (r + 1 < High) fetch(r + 1);
#pragma unroll
        for (int j = 0; j < Rows; ++j)
#pragma unroll
            for (int s = 0; s < K; ++s)
#pragma unroll
                for (int o = 0; o < Cols; ++o) sum[j][o] += f[o * StrideW + s] * g[j][s];
    }
    __half* y = a.y + (((long long)n * a.P + p) * a.Q + q) * a.ldy;
    KEEP_LOOP
    for (int j = 0; j < Rows; ++j) {
        if (p + j < a.P) finish<More>(a, c, sum[0], y, a.ldy, a.Q - q);
        y += (long long)a.Q * a.ldy;
#pragma unroll
        for (int o = 0; o < Cols && Rows == 2; ++o) sum[0][o] = sum[Rows - 1][o];
    }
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
// (15 + K) x (15 + K) inputs once, 8 channels a thread; a thread computes 4 channels of 8 outputs in a row.
template <int K>
DEVICE void tiled(Dw const& a) {
    constexpr int Side = 16, Cols = 8, Wide = Side + K - 1, Inputs = Cols - 1 + K;
    constexpr int Pitch = Wide * 4 + 4;  // tile[(row * Wide + column) * 4 + g + row * 4]: rows start on other banks
    __shared__ Half4 tile[Wide * Pitch];
    const int down = (a.P + Side - 1) / Side, n = blockIdx.z / down, p0 = (blockIdx.z - n * down) * Side, q0 = blockIdx.y * Side;
    const int c0 = blockIdx.x * 16, h0 = p0 - a.ph, w0 = q0 - a.pw;  // the blocks of a cache line's channels run together
    KEEP_LOOP
    for (int i = threadIdx.x; i < Wide * Wide * 2; i += 128) {
        const int row = (i >> 1) / Wide, column = (i >> 1) - row * Wide, g = (i & 1) * 2, h = h0 + row, w = w0 + column, c = c0 + 4 * g;
        const bool in = unsigned(h) < unsigned(a.H) && unsigned(w) < unsigned(a.W);
        const __half *from = a.x + (((long long)n * a.H + h) * a.W + w) * a.ldx + c, *none = reinterpret_cast<const __half*>(&zeros);
        const Half4 low = load(in && c < a.C ? from : none), high = load(in && c + 4 < a.C ? from + 4 : none);
        Half4* to = tile + row * Pitch + column * 4 + g;
        to[0] = low, to[1] = high;
    }
    __syncthreads();
    const int g = threadIdx.x & 3, c = c0 + 4 * g, row = threadIdx.x >> 2 & 15, column = (threadIdx.x >> 6) * Cols;
    const int p = p0 + row, q = q0 + column;
    if (c >= a.C || p >= a.P || q >= a.Q) return;
    Float4 sum[Cols] = {};
    Half4 next[K];
    const __half* taps = a.w + c;
    auto fetch = [&] {
#pragma unroll
        for (int s = 0; s < K; ++s) next[s] = load(taps), taps += a.C;
    };
    fetch();
    const Half4* from = tile + row * Pitch + column * 4 + g;
    KEEP_LOOP
    for (int r = 0; r < K; ++r, from += Pitch) {
        Float4 w[K], f[Inputs];
#pragma unroll
        for (int s = 0; s < K; ++s) w[s] = to_float(next[s]);
        if (r + 1 < K) fetch();
#pragma unroll
        for (int l = 0; l < Inputs; ++l) f[l] = to_float(from[l * 4]);
#pragma unroll
        for (int l = 0; l < Inputs; ++l)
#pragma unroll
            for (int o = 0; o < Cols; ++o)
                if (l - o >= 0 && l - o < K) sum[o] += f[l] * w[l - o];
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
    Float4 sum[T] = {};
    KEEP_LOOP
    for (int r = 0; r < across; ++r) {
        Half4 x[4], w[4];
        const __half* none = reinterpret_cast<const __half*>(&zeros);
        auto fetch = [&](int l) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int tap = l + j, h = h0 + (Down ? tap : r) * a.dh, v = w0 + (Down ? r : tap) * a.dw;
                const bool in = tap < inputs && unsigned(h) < unsigned(a.H) && unsigned(v) < unsigned(a.W);
                x[j] = load(in ? a.x + (((long long)n * a.H + h) * a.W + v) * a.ldx + c : none);
                w[j] = load(tap < along ? a.w + (long long)(Down ? tap * a.S + r : r * a.S + tap) * a.C + c : none);
            }
        };
        fetch(0);
        Float4 taps[T] = {};  // of the last T taps: output o adds input l times tap l - o
        KEEP_LOOP
        for (int l = 0; l < inputs; l += 4) {
            const Half4 xs[4] = {x[0], x[1], x[2], x[3]}, ws[4] = {w[0], w[1], w[2], w[3]};
            if (l + 4 < inputs) fetch(l + 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const Float4 f = to_float(xs[j]);
#pragma unroll
                for (int o = T - 1; o >= 0; --o) taps[o] = o ? taps[o - 1] : to_float(ws[j]), sum[o] += f * taps[o];
            }
        }
    }
    finish<true>(a, c, sum, a.y + (((long long)n * a.P + p) * a.Q + q) * a.ldy, (long long)step * (Down ? a.Q * a.ldy : a.ldy), count);
}
extern "C" __global__ void __launch_bounds__(128) dw_any(Dw const a) { any<1, false>(a); }
extern "C" __global__ void __launch_bounds__(128) dw_any_row4(Dw const a) { any<4, false>(a); }
extern "C" __global__ void __launch_bounds__(128) dw_any_row8(Dw const a) { any<8, false>(a); }
extern "C" __global__ void __launch_bounds__(128) dw_any_column(Dw const a) { any<4, true>(a); }
