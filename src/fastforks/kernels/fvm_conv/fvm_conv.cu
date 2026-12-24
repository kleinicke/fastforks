// Fused convolutions and NHWC helper kernels for classification CNNs, from fast-vision-models `fused_conv.cu` (exp 008).
// The Python wrapper (`__init__.py`) does the checks, allocations and layout handling.
//
//   y = (act((conv(x, w) + bias[k]) * scale[k] + shift[k] (+ res[n, p, q, k])) * gain + offset) (* times)
//   x, res, y: NHWC (= channels-last NCHW) fp16, w: KRSC fp16; times: a map like y or [K]
//   with the residual inside of act or, `AFTER`, as relu(act(..) + residual); act: see `activate`
// Requires C % 8 == 0 and K % 8 == 0 (16-byte vectors); groups 1.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

enum { AFTER = 1, COPY = 2, MAP = 4, AFFINE = 8, SLOPE = 16, TIMES = 32, MISH = 64 };
enum { LEAKY = 11, MISHED = 12 };  // activations besides those of act.h: the leaky relu of slope `gain`, mish
struct EpiArgs {
    const __half* res;    // [M, K] or null
    __half* y;            // [M, ldy] (ldy >= K: output into a channel slice of a wider buffer)
    int act, rare;        // rare: the sum of the flags above
    int ldy;
    __half* copy;         // COPY: a second buffer for the output, laid out as y; TIMES: the factors, those of row p from p * columns on
    const float* map;     // MAP: channel `at` of row p becomes map[p] - p % columns
    int at, columns;
    float gain, offset;   // AFFINE: v * gain + offset at the end, SLOPE: only for v < 0
};

#define FEW_CHANNELS  // the zero-padded RGB of a stem
#define VOLUME
#include "fused_conv.h"
#include "brick_conv.h"

// v * tanh(log(1 + exp(v)))
DEVICE float mish(float v) {
    const float e = __expf(fminf(v, 20.f)), q = e * (e + 2.f);
    return v * __fdividef(q, q + 2.f);
}

DEVICE void store(EpiArgs const& a, long long p, int n, int N, float (&v)[8]) {
    const bool after = a.rare & AFTER;
    if (a.res && !after) add(v, at8(a.res + p * N + n));
    activate(v, a.act);
    if (after) {
        add(v, at8(a.res + p * N + n));
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = fmaxf(v[k], 0.f);
    }
    uint4 out = pack(v);
    put8(a.y + p * a.ldy + n, out);
    if (__builtin_expect(a.rare & ~AFTER, 0)) {  // after the store, one at a time: before it, the map cost every conv 10 %
        if (a.rare & TIMES) {
            mul(v, at8(a.copy + p * a.columns + n));
            put8(a.y + p * a.ldy + n, pack(v));
        } else if (a.rare & MISH) {
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = mish(v[k]);
            put8(a.y + p * a.ldy + n, out = pack(v));
        } else if (a.rare & (AFFINE | SLOPE)) {
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = fmaf(v[k], a.rare & SLOPE && v[k] > 0 ? 1.f : a.gain, a.offset);
            put8(a.y + p * a.ldy + n, out = pack(v));
        }
        if (a.rare & COPY) put8(a.copy + p * a.ldy + n, out);
        if (a.rare & MAP && a.at / 8 == n / 8) {
            const __half value = __float2half(a.map[p] - float(int(unsigned(p) % unsigned(a.columns))));
            a.y[p * a.ldy + a.at] = value;
            if (a.rare & COPY) a.copy[p * a.ldy + a.at] = value;
        }
    }
}

// A conv's epilogue on its own: y = (act((x + bias) * scale + shift (+ res)) * gain + offset) (* times) of rows of C channels, V
// neighbours per thread. x and y may be channel slices (`ldx`, `ldy` halfs from row to row), y may be x. More: with gain, offset, times and
// the activations from LEAKY on, which cost the others 10 %.
struct Epilogue {
    const __half *x, *bias;
    const float *scale, *shift;
    const __half *res, *times;
    __half* y;
    long long total;
    int C, ldx, ldy, pitch, act, after;
    float gain, offset;
};
template <int V, bool More>
__global__ void epilogue_k(Epilogue const e) {
    using Vec = std::conditional_t<V == 8, uint4, std::conditional_t<V == 4, uint2, std::conditional_t<V == 2, unsigned, unsigned short>>>;
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x, p = i / (e.C / V);
    if (i >= e.total) return;
    const int n = int(i % (e.C / V)) * V;
    __align__(16) __half h[V], r[V], t[V];
    float v[V];
    *reinterpret_cast<Vec*>(h) = *reinterpret_cast<const Vec*>(e.x + p * e.ldx + n);
    if (e.res) *reinterpret_cast<Vec*>(r) = *reinterpret_cast<const Vec*>(e.res + p * e.C + n);
    if (More && e.times) *reinterpret_cast<Vec*>(t) = *reinterpret_cast<const Vec*>(e.times + p * e.pitch + n);
#pragma unroll
    for (int k = 0; k < V; ++k) {
        v[k] = __half2float(h[k]) + (e.bias ? __half2float(e.bias[n + k]) : 0.f);
        if (e.scale || e.shift) v[k] = fmaf(v[k], e.scale ? e.scale[n + k] : 1.f, e.shift ? e.shift[n + k] : 0.f);
        if (e.res && !e.after) v[k] += __half2float(r[k]);
    }
    if (!More || e.act < LEAKY) activate(v, e.act);
#pragma unroll
    for (int k = 0; k < V; ++k) {
        if (e.after) v[k] = fmaxf(v[k] + __half2float(r[k]), 0.f);
        if (More) v[k] = e.act == MISHED ? mish(v[k]) : e.act == LEAKY ? fmaxf(v[k], v[k] * e.gain) : fmaf(v[k], e.gain, e.offset);
        h[k] = __float2half(More && e.times ? v[k] * __half2float(t[k]) : v[k]);
    }
    *reinterpret_cast<Vec*>(e.y + p * e.ldy + n) = *reinterpret_cast<const Vec*>(h);
}

// max pool, NHWC fp16, 8 channels per thread (C % 8 == 0), -inf padding (PyTorch semantics, no ceil_mode / dilation)
__global__ void maxpool_nhwc8(const __half* __restrict__ x, __half* __restrict__ y, int N, int H, int W, int C8, int P, int Q,
                              int R, int S, int sh, int sw, int ph, int pw) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    long long total = (long long)N * P * Q * C8;
    if (i >= total) return;
    int c = i % C8; long long t = i / C8; int q = t % Q; t /= Q; int p = t % P; int n = t / P;
    __half2 m[4];
    for (int k = 0; k < 4; ++k) m[k] = __half2(__ushort_as_half(0xfc00), __ushort_as_half(0xfc00));
    for (int r = 0; r < R; ++r) {
        int h = p * sh - ph + r; if (h < 0 || h >= H) continue;
        for (int s2 = 0; s2 < S; ++s2) {
            int w = q * sw - pw + s2; if (w < 0 || w >= W) continue;
            uint4 v = __ldg(reinterpret_cast<const uint4*>(x + (((long long)n * H + h) * W + w) * C8 * 8) + c);
            const __half2* hv = reinterpret_cast<const __half2*>(&v);
            for (int k = 0; k < 4; ++k) m[k] = __hmax2(m[k], hv[k]);
        }
    }
    reinterpret_cast<uint4*>(y)[i] = *reinterpret_cast<uint4*>(m);
}

// network input: fp32 / fp16 NCHW (any strides via contiguous) -> fp16 NHWC with channels zero-padded to 8 (stem conv C 3 -> 8)
template <class T>
__global__ void input_nhwc8_k(const T* __restrict__ x, __half* __restrict__ y, int C, long long HW, long long total) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;   // one output pixel (8 channels) per thread
    if (i >= total) return;
    long long n = i / HW, hw = i % HW;
    __align__(16) __half o[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) o[c] = c < C ? __float2half((float)x[(n * C + c) * HW + hw]) : __float2half(0.f);
    reinterpret_cast<uint4*>(y)[i] = *reinterpret_cast<uint4*>(o);
}
// ---------------------------------------------------------------------------------------------------------------------
// C API. Pointers are device pointers, `st` a cudaStream_t; every launcher returns 0 on success. fvm_conv_fused also
// returns 1 for an unsupported geometry or a pointer off the multiple of 16 bytes, 2 if the shared-memory attribute cannot be
// set, 3 on a launch error and -1 for an unknown cfg; the other launchers return the cudaError_t of the launch.

// x [N, H, W, ldx] (C channels used, ldx 0 = C), w [K, R, S, C], bias fp16, scale, shift fp32 [K], res [N, P, Q, K] or null,
// y and its copy (or null) [N, P, Q, ldy] (ldy 0 = K), map [N, P, Q] or null, times [N, P, Q, pitch], [K] with pitch 0 or null.
// times: without copy, map, gain, offset and the activations from LEAKY on. `FUSED` in __init__.py packs it.
struct FusedArgs {
    const void *x, *w, *bias, *scale, *shift, *res;
    void *y, *copy;
    const float* map;
    const __half* times;
    int cfg, N, H, W, C, K, R, S, ph, pw, sh, sw, dh, dw, act, after, ldx, ldy, at, columns, pitch;
    float gain, offset;
};
extern "C" int fvm_conv_fused(const void* args, cudaStream_t st) {
    FusedArgs const& a = *(const FusedArgs*)args;
    uintptr_t at = 0;
    for (const void* p : {a.x, a.w, a.bias, a.scale, a.shift, a.res, (const void*)a.y, (const void*)a.copy, (const void*)a.times}) at |= uintptr_t(p);
    if (at % 16 || a.ldx % 8 || a.ldy % 8 || a.pitch % 8 || (a.after && !a.res)) return 1;
    Conv p = conv2d(a.x, a.w, a.N, a.H, a.W, a.C, a.K, a.R, a.S, a.ph, a.pw, a.sh, a.sw, a.bias, a.scale, a.shift, a.dh, a.dw);
    if (a.ldx > 0) p.ldx = a.ldx;
    const int more = a.act == LEAKY ? SLOPE : a.act == MISHED ? MISH : a.gain != 1 || a.offset ? AFFINE : 0;
    if ((a.times && (a.copy || a.map || more)) || (a.after && a.act >= LEAKY)) return 1;
    const int rare = (a.after ? AFTER : 0) + (a.copy ? COPY : 0) + (a.map ? MAP : 0) + (a.times ? TIMES : 0) + more;
    return run_conv(a.cfg, p, {(const __half*)a.res, (__half*)a.y, a.act < LEAKY ? a.act : 0, rare, a.ldy > 0 ? a.ldy : a.K,
                               (__half*)(a.times ? a.times : a.copy), a.map, a.at, a.times ? a.pitch : a.columns, a.gain, a.offset}, st);
}

// 3-D, packed: x [N, D, H, W, C], w [K, T, R, S, C] (geometry g: see `conv3d`), the rest as above
extern "C" int fvm_conv3d(int cfg, const void* x, const void* w, const int* g, const void* bias, const void* scale, const void* shift,
                          const void* res, void* y, int act, int after, cudaStream_t st) {
    if ((uintptr_t(res) | uintptr_t(y)) % 16 || (after && !res)) return 1;
    return run_conv(cfg, conv3d(x, w, g, bias, scale, shift), {(const __half*)res, (__half*)y, act, after ? AFTER : 0, g[5]}, st);
}

// 3x3x3 from bricks (`BrickConv`, which `p` points to); fp32: the sums. Returns 1 for what it does not take.
extern "C" int fvm_brick_conv(const void* p, int fp32, cudaStream_t st) {
    return fp32 ? brick_conv<Fp32>(*(const BrickConv*)p, st) : brick_conv<Fp16Steps>(*(const BrickConv*)p, st);
}
// the runs per image of its `moments`
extern "C" int fvm_brick_runs(const void* p) {
    BrickConv q = *(const BrickConv*)p;
    return brick_plan(q) ? q.runs : 0;
}
extern "C" int fvm_brick_norm(const void* moments, void* scale, const void* w, const void* b, int N, int runs, int K, float eps,
                              cudaStream_t st) {
    brick_norm<<<dim3((K + 31) / 32, N), 256, 0, st>>>((const float4*)moments, (float2*)scale, (const Hf*)w, (const Hf*)b, runs, K, eps);
    return (int)cudaGetLastError();
}

template <bool More>
static auto epilogue_of(int V) {
    return V == 8 ? epilogue_k<8, More> : V == 4 ? epilogue_k<4, More> : V == 2 ? epilogue_k<2, More> : epilogue_k<1, More>;
}

// x [M, ldx], y [M, ldy] fp16 (C channels used), bias fp16, scale, shift fp32 [C], res [M, C], times [M, pitch], [C] with pitch 0 or
// null; total: M * C. `EPILOGUE` in __init__.py packs it.
extern "C" int fvm_epilogue(const void* args, cudaStream_t st) {
    Epilogue e = *(const Epilogue*)args;
    if (e.after && (!e.res || e.act >= LEAKY)) return cudaErrorInvalidValue;
    const uintptr_t at = uintptr_t(e.x) | uintptr_t(e.res) | uintptr_t(e.y) | uintptr_t(e.times) | (e.ldx | e.ldy | e.pitch | e.C) * 2;
    const int V = at % 16 == 0 ? 8 : at % 8 == 0 ? 4 : at % 4 == 0 ? 2 : 1;
    const auto k = e.times || e.act >= LEAKY || e.gain != 1 || e.offset ? epilogue_of<true>(V) : epilogue_of<false>(V);
    e.total /= V;
    k<<<(e.total + 255) / 256, 256, 0, st>>>(e);
    return (int)cudaGetLastError();
}

// x [N, H, W, C] fp16, y [N, P, Q, C] (P, Q from the caller: ceil_mode is an output-size rule only)
extern "C" int fvm_maxpool(const void* x, void* y, int N, int H, int W, int C, int P, int Q, int R, int S, int sh, int sw, int ph, int pw,
                cudaStream_t st) {
    long long total = (long long)N * P * Q * (C / 8);
    maxpool_nhwc8<<<(total + 255) / 256, 256, 0, st>>>((const __half*)x, (__half*)y, N, H, W, C / 8, P, Q, R, S, sh, sw, ph, pw);
    return (int)cudaGetLastError();
}

// x [N, C <= 8, H, W] contiguous fp32 (f32 = 1) or fp16 -> y [N, H, W, 8] fp16, channels zero-padded
extern "C" int fvm_input_nhwc8(const void* x, void* y, int f32, int N, int C, long long HW, cudaStream_t st) {
    long long total = (long long)N * HW;
    if (f32)
        input_nhwc8_k<float><<<(total + 255) / 256, 256, 0, st>>>((const float*)x, (__half*)y, C, HW, total);
    else
        input_nhwc8_k<__half><<<(total + 255) / 256, 256, 0, st>>>((const __half*)x, (__half*)y, C, HW, total);
    return (int)cudaGetLastError();
}

