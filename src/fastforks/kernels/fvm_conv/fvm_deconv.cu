// Transposed convolutions (groups 1, dilation 1) of fp16 maps and volumes with the tiles of `fused_conv.h`:
//
//   y = act((conv_transpose(x, w) + bias[k]) * scale[k] + shift[k] (+ res[n, .., k]))   channels last; act, `after`: `fvm_conv.cu`
//
// With a stride s, the output rows s * r + j - padding of all phases 0 <= j < s read the same input rows r - U + 1 ... r, U = the
// filter's rows / s, each phase with U filter rows of its own. So this is one conv without a stride that has K filters per phase (a
// j of each axis), and whose epilogue stores every phase into its own rows and columns: as many products as in the transposed conv.
// If s does not divide the filter's rows, the last phases have one row less: a launch of their own spares the products with zeros.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <type_traits>

namespace deconv {  // `fvm_conv.cu` has the same templates with another epilogue

struct Axis {  // of depth, height, width
    int stride, base, size, phases;  // output row = stride * position + base + phase, if that is in 0 ... size - 1
    int positions, shift;            // n / positions, as in `Divide`
    unsigned mul;
    __device__ __forceinline__ int divide(int n) const { return int((unsigned long long)n * mul >> shift); }
};
struct EpiArgs {
    const __half *bias, *res;    // [K], [M, K] or null
    const float *scale, *shift;  // [K] or null
    __half* y;                   // [M, ldy]
    int act, after, ldy;
    Axis axis[3], filter;  // filter: column -> phase
};

#define FEW_CHANNELS
#define VOLUME
#include "fused_conv.h"

// V channels from column n on, of one phase
template <int V>
DEVICE void put(EpiArgs const& e, long long image, const int (&at)[3], int n, float* v) {
    int phase = e.filter.divide(n), row[3];
    const int K = e.filter.positions, k = n - phase * K;
#pragma unroll
    for (int i = 2; i >= 0; --i) {
        const Axis& a = e.axis[i];
        const int rest = phase / a.phases;
        row[i] = a.stride * at[i] + a.base + phase - rest * a.phases;
        if (unsigned(row[i]) >= unsigned(a.size)) return;
        phase = rest;
    }
    if (phase) return;  // zeros that fill up the columns
    const long long p = ((image * e.axis[0].size + row[0]) * e.axis[1].size + row[1]) * e.axis[2].size + row[2];
    float(&u)[V] = *reinterpret_cast<float(*)[V]>(v);
    auto plus = [&](const Hf* h) {
        if constexpr (V == 8) add(u, at8(h));
        else u[0] += __half2float(*h);
    };
    if (e.bias) plus(e.bias + k);
    if (__builtin_expect(e.scale || e.shift, 0))
#pragma unroll
        for (int i = 0; i < V; ++i) u[i] = fmaf(u[i], e.scale ? e.scale[k + i] : 1.f, e.shift ? e.shift[k + i] : 0.f);
    if (e.res && !e.after) plus(e.res + p * K + k);
    activate(u, e.act);
    if (__builtin_expect(e.after, 0)) {
        plus(e.res + p * K + k);
#pragma unroll
        for (int i = 0; i < V; ++i) u[i] = fmaxf(u[i], 0.f);
    }
    if constexpr (V == 8) put8(e.y + p * e.ldy + k, pack(u));
    else e.y[p * e.ldy + k] = __float2half(u[0]);
}
DEVICE void store(EpiArgs const& e, long long p, int n, int, float (&v)[8]) {
    int at[3], q = int(p);
#pragma unroll
    for (int i = 2; i >= 0; --i) {
        const int next = e.axis[i].divide(q);
        at[i] = q - next * e.axis[i].positions;
        q = next;
    }
    if (__builtin_expect(e.filter.positions % 8 == 0, 1)) return put<8>(e, q, at, n, v);
#pragma unroll 1  // the code of one
    for (int i = 0; i < 8; ++i) {
        put<1>(e, q, at, n + i, v);
#pragma unroll
        for (int j = 0; j < 7; ++j) v[j] = v[j + 1];
    }
}
static Axis axis(int positions, int stride = 0, int base = 0, int size = 0, int phases = 0) {
    const Divide d(positions);
    return {stride, base, size, phases, positions, d.shift, d.mul};
}

}  // namespace deconv

// The phases first ... first + phases - 1 of each axis. Packed x [N, D, H, W, C]; w [phases * K, rounded up to 8, *taps, C]: the tap i
// of phase j is the transposed conv's filter row j + stride * (taps - 1 - i), or 0 beyond its end; res packed.
// g: N, D, H, W, C, K, taps, padding, stride, output size, first, phases (3 each). Returns as `fvm_conv_fused`.
extern "C" int fvm_deconv(int cfg, const void* x, const void* w, const int* g, const void* bias, const void* scale, const void* shift,
                          const void* res, void* y, int act, int after, int ldy, cudaStream_t st) {
    using namespace deconv;
    const int C = g[4], K = g[5], *taps = g + 6, *pad = g + 9, *stride = g + 12, *size = g + 15, *first = g + 18,
              *phases = g + 21;
    if ((uintptr_t(bias) | uintptr_t(res) | uintptr_t(y)) % (K % 8 ? 2 : 16) || (K % 8 == 0 && ldy % 8) || (after && !res)) return 1;
    EpiArgs e{(const Hf*)bias, (const Hf*)res, (const float*)scale, (const float*)shift, (Hf*)y, act, after, ldy, {}, axis(K)};
    int left[3], filters = K;
    for (int i = 0; i < 3; ++i) {
        const int s = stride[i];
        int skip = min((pad[i] + s - first[i] - phases[i]) / s, taps[i] - 1);  // positions before row 0
        int positions = (size[i] - 1 + pad[i] - first[i] + s) / s - skip;
        if (skip < 0 || size[i] < 1) return 1;
        if (positions < 1) return 0;  // no output row has these phases
        // `run_conv` takes the planes of x as images if the filter has one: only right for as many positions. Else start a plane earlier.
        if (i == 0 && taps[0] == 1 && positions != g[1]) --skip, ++positions;
        left[i] = taps[i] - 1 - skip;
        e.axis[i] = axis(positions, s, skip * s + first[i] - pad[i], size[i], phases[i]);
        filters *= phases[i];
    }
    Conv p = conv2d(x, w, g[0], g[2], g[3], C, (filters + 7) / 8 * 8, taps[1], taps[2], left[1], left[2], 1, 1);
    p.D = g[1], p.T = taps[0], p.pt = left[0];
    p.O = e.axis[0].positions, p.P = e.axis[1].positions, p.Q = e.axis[2].positions;
    return run_conv(cfg, p, e, st);
}
