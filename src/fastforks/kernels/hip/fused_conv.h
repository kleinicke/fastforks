// The convolution and GEMM of `../fused_conv.h` for AMD GPUs, on the matrix instructions of RDNA 3 (WMMA). A library that
// includes "fused_conv.h" gets this file in its HIP build. Same interface: the library defines `EpiArgs` before the include
// and `store` after it, and calls `run_conv` / `run_gemm`. The structs and helpers up to `Divide` are those of the other file.
//
// One instruction multiplies 16 filters by 16 pixels over 16 channels, a wave (32 lanes) at a time. Each lane brings one
// filter's and one pixel's 16 channels, lanes 16-31 the same as 0-15: as our tensors are channels-last, that is a plain load of
// 32 bytes. A wave computes its tile of the output on its own, straight from global memory through the caches (`Alone`). Large
// convs are limited by the traffic from the L2 cache; there the waves of a group share what they load (`Shared`). Few or narrow
// outputs do not fill the GPU, and a wave waits for its loads; there several waves split the channels of a sum (`Split`). Sums
// are fp32, as fast as fp16 here.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <type_traits>

#include "act.h"
#include "wmma.h"

using Hf = __half;

// The library's epilogue: finishes and stores v = (sum + bias) * scale + shift, the 8 channels n ... n + 7 (of N) of output row p.
DEVICE void store(EpiArgs const& a, long long p, int n, int N, float (&v)[8]);
DEVICE uint4 at8(const Hf* p) { return *reinterpret_cast<const uint4*>(p); }
DEVICE void put8(Hf* p, uint4 v) { *reinterpret_cast<uint4*>(p) = v; }
DEVICE uint4 pack(const float (&v)[8]) {
    __align__(16) __half h[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) h[k] = __float2half(v[k]);
    return *reinterpret_cast<const uint4*>(h);
}
DEVICE void add(float (&v)[8], uint4 h) {
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] += __half2float(reinterpret_cast<const __half*>(&h)[k]);
}
DEVICE void mul(float (&v)[8], uint4 h) {
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] *= __half2float(reinterpret_cast<const __half*>(&h)[k]);
}

// y[N * P * Q, K] = epilogue((x * w + bias) * scale + shift): x [N, H, W, C] with `ldx` halfs from pixel to pixel, w [K, R, S, C].
// `VOLUME`: y[N * O * P * Q, K], x [N, D, H, W, C], w [K, T, R, S, C].
struct Conv {
    const Hf *x, *w;
    int N, H, W, C, K, R, S, ph, pw, sh, sw, P, Q;
    long long ldx;
    const Hf* bias = nullptr;  // [K] or null, as the next two
    const float *scale = nullptr, *shift = nullptr;
    int dh = 1, dw = 1;
    int D = 1, T = 1, pt = 0, st = 1, O = 1;
    bool exact = false;
};
// Finishes the sums of the 8 channels from n on: v = (v + bias) * scale + shift.
struct Columns {
    uint4 bias;
    float4 scale[2], shift[2];
    DEVICE Columns() {}
    DEVICE Columns(Conv const& p, int n) : bias(p.bias ? at8(p.bias + n) : uint4{}) {
        if (__builtin_expect(p.scale || p.shift, 0))
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                scale[k] = p.scale ? reinterpret_cast<const float4*>(p.scale + n)[k] : make_float4(1, 1, 1, 1);
                shift[k] = p.shift ? reinterpret_cast<const float4*>(p.shift + n)[k] : make_float4(0, 0, 0, 0);
            }
    }
    DEVICE void operator()(Conv const& p, float (&v)[8]) const {
        add(v, bias);
        if (__builtin_expect(p.scale || p.shift, 0))
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = fmaf(v[k], (&scale[k / 4].x)[k % 4], (&shift[k / 4].x)[k % 4]);
    }
};
__host__ __device__ inline int out_size(int in, int taps, int pad, int stride, int dilation = 1) {
    return (in + 2 * pad - dilation * (taps - 1) - 1) / stride + 1;
}
static Conv conv2d(const void* x, const void* w, int N, int H, int W, int C, int K, int R, int S, int ph, int pw, int sh, int sw,
                   const void* bias = nullptr, const void* scale = nullptr, const void* shift = nullptr, int dh = 1, int dw = 1) {
    return {(const Hf*)x, (const Hf*)w, N, H, W, C, K, R, S, ph, pw, sh, sw, out_size(H, R, ph, sh, dh), out_size(W, S, pw, sw, dw),
            C, (const Hf*)bias, (const float*)scale, (const float*)shift, dh, dw};
}

// What the callers name of the other file: all sums are fp32 here, so its choices do not change anything.
struct Fp16Steps {};
struct Fp32 {};
static constexpr int ACC32 = 64;
static constexpr int EXACT = 128;
static bool smem_attr(const void*, int, int*) { return true; }  // a kernel's dynamic shared memory needs no attribute

struct Divide {  // n / by for 0 <= n < 2^31
    int by, shift = 31;
    unsigned mul = 0;
    constexpr Divide(int by) : by(by) {
        while (1ll << (shift - 31) < by) ++shift;
        mul = unsigned(((1ull << shift) + by - 1) / by);
    }
    DEVICE int operator()(int n) const { return int((unsigned long long)n * mul >> shift); }
};

// ---------------------------------------------------------------- tiles of 16 MM rows x 16 NN channels of the output per wave
template <class EpiArgs_>
struct Params_ {
    Conv p;
    EpiArgs_ e;
    Divide image, plane, row;  // output row -> image, plane of the image, row of the plane
    Divide parts = 1;          // see `start`
};
using Params = Params_<EpiArgs>;

// One row of the output: where the filter's first position is in x.
template <bool Volume>
struct Pixel {
    Global x;
    int h, v, d;
    DEVICE Pixel() {}
    DEVICE Pixel(Params const& P, int o, int rows) {
        Conv const& p = P.p;
        if (o >= rows) o = 0;  // `finish` drops the sums
        const int image = P.image(o), q = o - image * P.image.by, t = Volume ? P.plane(q) : 0, pq = q - t * P.plane.by, r = P.row(pq);
        h = r * p.sh - p.ph;
        v = (pq - r * p.Q) * p.sw - p.pw;
        d = t * p.st - p.pt;
        x = (Global)p.x + ((((long long)image * p.D + d) * p.H + h) * p.W + v) * p.ldx;
    }
    DEVICE bool in(Conv const& p, int l, int r, int s) const {
        if (__builtin_constant_p(p.W) && p.W < 0) return true;  // PRODUCT
        return (unsigned)(h + r * p.dh) < (unsigned)p.H & (unsigned)(v + s * p.dw) < (unsigned)p.W & (!Volume || (unsigned)(d + l) < (unsigned)p.D);
    }
    DEVICE Global at(Conv const& p, int l, int r, int s) const {
        return x + (((long long)l * p.H + r * p.dh) * p.W + s * p.dw) * p.ldx;
    }
};
DEVICE Global filter(Conv const& p, int k) { return (Global)p.w + (long long)(k < p.K ? k : 0) * p.T * p.R * p.S * p.C; }

// The channel where the sums of a product's `block` of filters start; after the last channel they go on at 0. Rows that are 2^n
// bytes apart lie in the same part of the memory, and blocks that all start at 0 wait for it together (1024 x 512 -> 2048: 61 us,
// 44 so; 1024 x 1024 -> 1024 1.7 times as fast). The rows of an output channel all sum in one order. AMD's libraries do the same,
// also 256 bytes a step (`StaggerU` in Tensile). Convs of more taps do not gain: their filters are further apart.
static int parts(Conv const& p) { return p.T * p.R * p.S > 1 || p.C % 16 || p.C < 256 ? 1 : p.C / 128; }
DEVICE int start(Params const& P, int block) { return (block - P.parts(block) * P.parts.by) * 128; }

template <int MM, int NN>
struct Wave {
    Float8 acc[MM * NN];
    DEVICE Wave() {
#pragma unroll
        for (int i = 0; i < MM * NN; ++i) acc[i] = Float8{};
    }
    DEVICE void accumulate(Half16 const (&w)[NN], Half16 const (&x)[MM]) {
#pragma unroll
        for (int i = 0; i < MM; ++i)
#pragma unroll
            for (int j = 0; j < NN; ++j)
                acc[i * NN + j] = multiply(w[j], x[i], acc[i * NN + j]);
    }
    // One piece of 8 channels at a time, as a loop that shifts the sums down: after every launch the code comes from memory
    // again, at 1 KB/us, and a copy of `store` for every piece took 1 us each.
    DEVICE void finish(Params const& P, int m, int n, int rows) {
        const int lane = threadIdx.x & 15, high = threadIdx.x & 16 ? 8 : 0;
        int i = 0, j = 0;
#pragma clang loop unroll(disable)
        for (int piece = 0; piece < MM * NN; ++piece) {
            const int c = n + j * 16 + high, o = m + i * 16 + lane;
            float v[8];
            eight(acc[0], v);  // by all lanes: they take values from each other
            if (c < P.p.K && o < rows) {
                Columns(P.p, c)(P.p, v);
                store(P.e, o, c, P.p.K, v);
            }
#pragma unroll
            for (int k = 1; k < MM * NN; ++k) acc[k - 1] = acc[k];
            if (++j == NN) j = 0, ++i;
        }
    }
};

template <int MM, int NN, bool Volume>
struct Alone {
    static constexpr int TM = 16 * MM, TN = 16 * NN, Threads = 32, Bytes = 0;
    DEVICE static void run(Params const& P, int m, int n, int rows) {
        Conv const& p = P.p;
        const int lane = threadIdx.x & 15;
        Wave<MM, NN> wave;
        Pixel<Volume> pixel[MM];
        Global w[NN];
#pragma unroll
        for (int i = 0; i < MM; ++i) pixel[i] = Pixel<Volume>(P, m + i * 16 + lane, rows);
#pragma unroll
        for (int j = 0; j < NN; ++j) w[j] = filter(p, n + j * 16 + lane);
        const int first = start(P, n / TN);
        for (int l = 0; l < (Volume ? p.T : 1); ++l)
            for (int r = 0; r < p.R; ++r)
                for (int s = 0; s < p.S; ++s) {
                    Global x[MM];
                    int step[MM];
#pragma unroll
                    for (int i = 0; i < MM; ++i) {
                        const bool in = pixel[i].in(p, l, r, s);
                        x[i] = in ? pixel[i].at(p, l, r, s) : (Global)(const Hf*)zeros;
                        step[i] = in ? -1 : 0;
                    }
                    int left = p.C / 16, turn = first ? left - first / 16 : 0;  // the steps left, and those before channel 0
                    auto stage = [&](bool half) {
                        Half16 a[NN], b[MM];
                        const int next = --turn ? 16 : 16 - p.C;
#pragma unroll
                        for (int j = 0; j < NN; ++j) a[j] = load(w[j], half), w[j] += half ? 8 : next;
#pragma unroll
                        for (int i = 0; i < MM; ++i) b[i] = load(x[i], half), x[i] += next & step[i];
                        wave.accumulate(a, b);
                    };
#pragma unroll
                    for (int j = 0; j < NN; ++j) w[j] += first;
#pragma unroll
                    for (int i = 0; i < MM; ++i) x[i] += first & step[i];
                    for (; left; --left) stage(false);
                    if (p.C % 16) stage(true);
                }
        wave.finish(P, m, n, rows);
    }
};

// `Alone` with G waves that each sum up a part of the channels: a wave waits some 160 ns for the loads of each step, and in the
// meantime others can multiply.
template <int MM, int NN, int G, bool Volume>
struct Split {
    static constexpr int TM = 16 * MM, TN = 16 * NN, Threads = 32 * G, Pieces = MM * NN, Bytes = Threads * Pieces * 32;
    DEVICE static void run(Params const& P, int m, int n, int rows) {
        Conv const& p = P.p;
        extern __shared__ __align__(128) char smem[];
        const int t = threadIdx.x, lane = t & 15, own = t / 32, high = t & 16 ? 8 : 0;
        const int steps = (p.C + 15) / 16, part = (steps + G - 1) / G, from = min(own * part, steps), count = min(part, steps - from);
        const bool half = p.C % 16 && from + count == steps;  // the last step
        Wave<MM, NN> wave;
        Pixel<Volume> pixel[MM];
        Global w[NN];
#pragma unroll
        for (int i = 0; i < MM; ++i) pixel[i] = Pixel<Volume>(P, m + i * 16 + lane, rows);
#pragma unroll
        for (int j = 0; j < NN; ++j) w[j] = filter(p, n + j * 16 + lane) + from * 16;
        if (count)
            for (int l = 0; l < (Volume ? p.T : 1); ++l)
                for (int r = 0; r < p.R; ++r)
                    for (int s = 0; s < p.S; ++s) {
                        Global x[MM];
                        int step[MM];
#pragma unroll
                        for (int i = 0; i < MM; ++i) {
                            const bool in = pixel[i].in(p, l, r, s);
                            x[i] = in ? pixel[i].at(p, l, r, s) + from * 16 : (Global)(const Hf*)zeros;
                            step[i] = in ? 16 : 0;
                        }
#pragma clang loop unroll(disable)
                        for (int left = count; left; --left) {
                            Half16 a[NN], b[MM];
#pragma unroll
                            for (int j = 0; j < NN; ++j) a[j] = load(w[j], half && left == 1), w[j] += 16;
#pragma unroll
                            for (int i = 0; i < MM; ++i) b[i] = load(x[i], half && left == 1), x[i] += step[i];
                            wave.accumulate(a, b);
                        }
#pragma unroll
                        for (int j = 0; j < NN; ++j) w[j] += p.C - count * 16;
                    }
        SHARED Float8* sums = (SHARED Float8*)smem;  // [piece][thread]
#pragma unroll
        for (int k = 0; k < Pieces; ++k) sums[k * Threads + t] = wave.acc[k];
        sync_shared();
#pragma clang loop unroll(disable)
        for (int k = own; k < Pieces; k += G) {
            Float8 sum = sums[k * Threads + t % 32];
#pragma unroll
            for (int g = 1; g < G; ++g) sum += sums[k * Threads + g * 32 + t % 32];
            const int c = n + k % NN * 16 + high, o = m + k / NN * 16 + lane;
            float v[8];
            eight(sum, v);
            if (c < p.K && o < rows) {
                Columns(p, c)(p, v);
                store(P.e, o, c, p.K, v);
            }
        }
    }
};

// GM x GN waves in a group: each thread brings one row of 16 channels a stage, a pixel's or a filter's, to shared memory.
// The loads of four stages run during the products of the four before (577 x 768 -> 3072: 99 -> 73 us). `Alone` gains nothing from it.
template <int MM, int NN, int GM, int GN, bool Volume>
struct Shared {
    static constexpr int TM = 16 * MM * GM, TN = 16 * NN * GN, Threads = 32 * GM * GN, Stages = 4;
    static constexpr int Stage = Threads * 32, Bytes = Stages * Stage;
    static_assert(TM + TN == Threads && TM % 32 == 0, "a wave brings only pixels or only filters, a thread one");
    DEVICE static void run(Params const& P, int m, int n, int rows) {
        Conv const& p = P.p;
        extern __shared__ __align__(128) char smem[];
        const int t = threadIdx.x, lane = t & 15, own = t / 32;
        const bool pixels = t < TM;
        Wave<MM, NN> wave;
        Pixel<Volume> pixel;
        Global w;
        if (pixels) pixel = Pixel<Volume>(P, m + t, rows);
        else w = filter(p, n + t - TM);
        const int first = start(P, n / TN);
        int l = 0, r = 0, s = 0, c = first;
        Half16 next[Stages];
        auto fetch = [&](int stage) {
            const bool half = c + 8 == p.C;
            Global at;
            if (pixels) at = pixel.in(p, l, r, s) ? pixel.at(p, l, r, s) + c : (Global)(const Hf*)zeros;
            else at = w + c;
            next[stage] = load(at, half);
            c += 16;
            if (c >= p.C) {
                c = 0;
                if (p.T * p.R * p.S == 1) return;
                if (!pixels) w += p.C;
                if (++s == p.S) s = 0, ++r;
                if (r == p.R) r = 0, ++l;
            }
        };
        const int mx = own % GM * 16 * MM, nx = own / GM * 16 * NN;
        const char *from_x = smem + (mx + lane) * 32, *from_w = smem + (TM + nx + lane) * 32;
        auto fetch_all = [&](int left) {
#pragma unroll
            for (int q = 0; q < Stages; ++q)
                if (q < left) fetch(q);
        };
        int left = p.T * p.R * p.S * ((p.C + 15) / 16);
        fetch_all(left);
        for (; left > 0; left -= Stages) {
            const int now = left < Stages ? left : Stages;
#pragma unroll
            for (int q = 0; q < Stages; ++q)
                if (q < now) *(SHARED Half16*)(smem + q * Stage + t * 32) = next[q];
            fetch_all(left - Stages);  // they run during the products
            sync_shared();
            for (int q = 0; q < now; ++q) {
                Half16 a[NN], b[MM];
#pragma unroll
                for (int j = 0; j < NN; ++j) a[j] = *(const SHARED Half16*)(from_w + q * Stage + j * 512);
#pragma unroll
                for (int i = 0; i < MM; ++i) b[i] = *(const SHARED Half16*)(from_x + q * Stage + i * 512);
                wave.accumulate(a, b);
            }
            sync_shared();
        }
        wave.finish(P, m + mx, n + nx, rows);
    }
};

// What a launch does not need is not in its code. After every launch the code comes from memory again: 1.15 us per KB that runs and 0.2 per
// jump over 200 bytes or more, on top of 5.2 us for an empty kernel (RX 7900 XTX, WSL2). PLAIN: no scale, shift or rare step of the
// epilogue. PRODUCT: that, and each row of the output is of one row of x. LINEAR: that, without an activation.
enum Case { ANY, PLAIN, PRODUCT, LINEAR };
#define FIELD(name)  /* of an EpiArgs that may have it */                                                   \
    template <class E>                                                                                      \
    __host__ __device__ auto name##_of(E const& e, int) -> decltype(int(e.name)) { return e.name; }         \
    template <class E>                                                                                      \
    __host__ __device__ int name##_of(E const&, long) { return 0; }                                         \
    template <class E>                                                                                      \
    DEVICE auto no_##name(E& e, int) -> decltype(void(e.name = 0)) { e.name = 0; }                          \
    template <class E>                                                                                      \
    DEVICE void no_##name(E&, long) {}
FIELD(rare)
FIELD(after)
FIELD(act)
FIELD(mode)
#undef FIELD
static Case case_of(Conv const& p, EpiArgs const& e) {
    if (p.scale || p.shift || rare_of(e, 0) || after_of(e, 0)) return ANY;
    const bool one = p.T * p.R * p.S == 1 && p.N * p.D * p.O * p.H * p.P == 1 && p.W == p.Q && !(p.ph | p.pw | p.pt) && p.sw == 1;
    return !one ? PLAIN : act_of(e, 0) || mode_of(e, 0) ? PRODUCT : LINEAR;
}

template <Case C, class E>
DEVICE void known(Conv& p, E& e) {
    if (C != ANY) p.scale = p.shift = nullptr, no_rare(e, 0), no_after(e, 0);
    if (C == LINEAR) no_act(e, 0), no_mode(e, 0);
}

// A launch of x by y blocks and, in its kernel, the block's place. RDNA 4 numbers blocks in y and z with 16 bits (in x with 32), and maps
// have more rows of tiles: there (`FLAT_GRID`, tools/build_hip_kernels.py) all blocks are in x, in the same order. Macros, so that the
// code for RDNA 3 is the same as without them.
#ifdef FLAT_GRID
#define GRID(x, y) dim3((unsigned)(x) * (unsigned)(y))
#define BLOCK_X(across) (blockIdx.x % (unsigned)(across))
#define BLOCK_Y(across) (blockIdx.x / (unsigned)(across))
#else
#define GRID(x, y) dim3(x, y)
#define BLOCK_X(across) blockIdx.x
#define BLOCK_Y(across) blockIdx.y
#endif

template <class F, Case C>
__global__ __attribute__((amdgpu_flat_work_group_size(F::Threads, F::Threads))) void fused_kernel(Params const given) {
    Params P = given;
    const int rows = P.p.N * P.image.by;
    known<C>(P.p, P.e);
    if (C >= PRODUCT) {
        P.p.N = P.p.D = P.p.O = P.p.H = P.p.P = P.p.T = P.p.R = P.p.S = P.p.sh = P.p.sw = P.p.st = P.p.dh = P.p.dw = 1;
        P.p.ph = P.p.pw = P.p.pt = 0, P.p.W = -1;
        P.image.mul = P.plane.mul = P.row.mul = 0;
    }
#define ACROSS ((P.p.K + F::TN - 1) / F::TN)
    F::run(P, BLOCK_Y(ACROSS) * F::TM, BLOCK_X(ACROSS) * F::TN, rows);
#undef ACROSS
}

// The other file's tile for the kernels that run one themselves (`vol_norm`): a block takes 128 rows and TN_ columns
template <class Sum, bool, int TM_, int TN_, int WN, int>
struct Fused {
    static constexpr int TM = TM_, TN = TN_, Threads = TN == 32 ? 128 : 256, PerSM = Threads == 128 ? 4 : 2, Frags = 1;
    static constexpr int GN = TN / WN, GM = Threads / 32 / GN, MM = TM / 16 / GM;
    struct Params {
        Conv p;
        EpiArgs e;
        Divide image, plane, row;
        bool dense, volume;
    };
    DEVICE static void run(Params const&, int, int, unsigned, int, float*, Columns&) {}
    DEVICE static void finish(Conv const& p, EpiArgs const& e, int rows, int, int m, int n, float*, int wave, float*, Columns const&) {
        const Params_<EpiArgs> P{p, e, 1 << 30, 1 << 30, 1 << 30};
        Alone<MM, WN / 16, false>::run(P, m + wave % GM * 16 * MM, n + wave / GM * WN, rows);
    }
};

template <class F>
static int run(Conv const& p, EpiArgs const& e, cudaStream_t st) {
    const int rows = p.N * p.O * p.P * p.Q;
    const Params P{p, e, p.O * p.P * p.Q, p.P * p.Q, p.Q, parts(p)};
    const dim3 blocks = GRID((p.K + F::TN - 1) / F::TN, (rows + F::TM - 1) / F::TM);
    switch (case_of(p, e)) {
        case ANY: fused_kernel<F, ANY><<<blocks, F::Threads, F::Bytes, st>>>(P); break;
        case PLAIN: fused_kernel<F, PLAIN><<<blocks, F::Threads, F::Bytes, st>>>(P); break;
        case PRODUCT: fused_kernel<F, PRODUCT><<<blocks, F::Threads, F::Bytes, st>>>(P); break;
        case LINEAR: fused_kernel<F, LINEAR><<<blocks, F::Threads, F::Bytes, st>>>(P);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 3;
}

// The epilogue alone, 8 channels of a row per thread: x holds the packed sums [rows, K].
template <Case C, class E>
__global__ void products_kernel(Conv const given, E const steps, long long total) {
    Conv p = given;
    E e = steps;
    known<C>(p, e);
    const long long i = blockIdx.x * 256ll + threadIdx.x, row = i / (p.K / 8);
    const int n = int(i % (p.K / 8)) * 8;
    if (i >= total) return;
    float v[8] = {};
    add(v, at8(p.x + i * 8));
    Columns(p, n)(p, v);
    store(e, row, n, p.K, v);
}

// 3 x 3 filters by Winograd's F(4 x 4, 3 x 3): 36 products of transformed tiles and filters for 16 pixels instead of 144. At the points
// 0, 5/8, -5/8, 3/2, -3/2 and infinity: a mean rounding error of 1.3e-3 of the mean output for noise, 2.4e-3 with 1 and 2 (or 1 and 1/2)
// instead. Powers of two move from the tiles and filters to the sums, so that their largest values stay about those of the map and the
// weight.
struct Winograd {
    typedef float V __attribute__((ext_vector_type(4)));
    typedef _Float16 Halfs __attribute__((ext_vector_type(4)));
    DEVICE static V load(const Hf* p) { return __builtin_convertvector(*(GLOBAL Halfs*)(Global)p, V); }
    DEVICE static void put(Hf* p, V v) {
        *(__attribute__((address_space(1))) Halfs*)(uintptr_t)p = __builtin_convertvector(v, Halfs);
    }
    // Where channel c of `wide` of a tile (or filter) is at a point (row, column): 16 tiles x 16 channels after each other, as the
    // matrix instruction takes them, those of a column's 6 points in a row. So tiles and channels are rounded up to 16.
    DEVICE static long long at(int tile, int c, int wide, int row, int column) {
        return ((((long long)(tile / 16) * 6 + column) * (wide / 16) + c / 16) * 6 + row) * 256 + tile % 16 * 16 + c % 16;
    }
    __host__ __device__ static int up16(int n) { return (n + 15) / 16 * 16; }
    // The tiles along `size` pixels, and pixel i of a tile: those of a conv with dilation d are d apart.
    __host__ __device__ static int tiles(int size, int d) { return (size + 4 * d - 1) / (4 * d) * d; }
    DEVICE static int pixel(int tile, int d, int i) { return tile % d + (tile / d * 4 + i) * d; }
    DEVICE static void tile(V (&v)[6]) {
        const V e = v[2] * 0.38722689f - v[4] * 0.17210084f, o = v[1] * 0.24201681f - v[3] * 0.10756303f;
        const V f = v[4] * 0.23902894f - v[2] * 0.09337068f, q = v[3] * 0.35854342f - v[1] * 0.14005602f;
        const V zero = v[0] * 0.25f - v[2] * 0.75111111f + v[4] * 0.28444444f, end = v[1] * 0.21972656f - v[3] * 0.66015625f + v[5] * 0.25f;
        v[0] = zero, v[1] = e + o, v[2] = e - o, v[3] = f + q, v[4] = f - q, v[5] = end;
    }
    DEVICE static void taps(V (&v)[6]) {  // of three
        const V a = v[0], b = v[1], c = v[2];
        const V e = a * 0.5f + c * 0.1953125f, o = b * 0.3125f, f = a * 0.25f + c * 0.5625f, q = b * 0.375f;
        v[1] = e + o, v[2] = e - o, v[3] = f + q, v[4] = f - q, v[5] = c;
    }
    DEVICE static void pixels(Float8 const (&m)[6], Float8 (&y)[4]) {
        const Float8 a = m[1] + m[2], b = m[1] - m[2], c = m[3] + m[4], d = m[3] - m[4];
        y[0] = m[0] * 4.f + a * 8.f + c * 2.f, y[1] = b * 5.f + d * 3.f, y[2] = a * 3.125f + c * 4.5f, y[3] = b * 1.953125f + d * 6.75f + m[5] * 4.f;
    }
};
// x holds the tiles and w the filters of `fvm_tiles`, the map's channels / 8 are in the bits from 12 on, and C is 8 * (the first row
// of tiles << 12 | how many). `STACK`: of each plane of a volume, else the rows of all images are one after the other.
static constexpr int WINOGRAD = 256, STACK = 512;
typedef float Eight __attribute__((ext_vector_type(8)));

template <int N>
DEVICE float from_lane(float x) {  // the value of lane `lane ^ N` of the 16
    return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0u, __builtin_bit_cast(unsigned, x), 0x160 + N, 15, 15, true));
}
DEVICE float all_lanes(float x) {  // the 16 lanes' sum
    x += from_lane<1>(x), x += from_lane<2>(x), x += from_lane<4>(x);
    return x + from_lane<8>(x);
}
// x[lane % 8], with `Sum` of all 16 lanes: a lane gives away the half it does not need, three times.
template <bool Sum>
DEVICE float own_channel(Eight x, int lane) {
#pragma unroll
    for (int j = 0; j < 4; ++j) x[j] = (lane & 4 ? x[j + 4] : x[j]) + (Sum ? from_lane<4>(lane & 4 ? x[j] : x[j + 4]) : 0.f);
#pragma unroll
    for (int j = 0; j < 2; ++j) x[j] = (lane & 2 ? x[j + 2] : x[j]) + (Sum ? from_lane<2>(lane & 2 ? x[j] : x[j + 2]) : 0.f);
    const float a = (lane & 1 ? x[1] : x[0]) + (Sum ? from_lane<1>(lane & 1 ? x[0] : x[1]) : 0.f);
    return Sum ? a + from_lane<8>(a) : a;
}

enum WinogradOf { MAPS, PLANES, MOMENTS };  // MOMENTS: planes, and their output's moments (without activation and residual)
struct Moments {  // [N, runs, K]: of a block's part of an output plane some value v, the sums of y - v and (y - v)^2, the number of pixels
    float4* to;
    int runs, first;  // runs per image, those of this launch
};

// A block takes 32 tiles and 32 filters. Each of its 6 waves sums up the products of 6 points, a column of the 36, and makes 4 rows of
// them in registers. Then, 16 tiles and 16 filters at a time, every thread of 4 waves gets the 6 columns of its row through shared
// memory and finishes 4 pixels of 8 channels. So the sums, as large as the tiles, never go through memory. `Stack`: a volume's output
// plane sums the products of T planes with the filters' T parts. 240 registers: with more, a compute unit takes one block instead of two.
template <Case C, WinogradOf Of, class E>
__global__ __attribute__((amdgpu_flat_work_group_size(192, 192), amdgpu_num_vgpr(240))) void winograd_kernel(Conv const given, E const steps, int channels, Moments const moments) {
    constexpr bool Stack = Of != MAPS;
    extern __shared__ __align__(128) char smem[];
    SHARED Float8* sums = (SHARED Float8*)smem;  // [column][row][lane]
    Conv p = given;
    E e = steps;
    known<C>(p, e);
    const int across = Winograd::tiles(p.Q, p.dw), down = Winograd::tiles(p.P, p.dh), tiles = (p.C >> 3 & 4095) * across, blocks = (tiles + 31) / 32;
    const int t = threadIdx.x, lane = t & 15, own = __builtin_amdgcn_readfirstlane(t / 32), high = t & 16 ? 8 : 0, n = BLOCK_X((p.K + 31) / 32) * 32;
    const int plane = Stack ? BLOCK_Y((p.K + 31) / 32) / blocks : 0, first = (BLOCK_Y((p.K + 31) / 32) - plane * blocks) * 32, wide = Winograd::up16(channels);
    const long long step = (long long)Winograd::up16(tiles) * 36 * wide;  // from plane to plane
    Global x[2], w[2];  // lane 0's: the same for the whole wave, so that only `lane` takes a vector register
#pragma unroll
    for (int i = 0; i < 2; ++i) {  // 16 beyond the last ones: those again, `store` drops them
        x[i] = (Global)p.x + Winograd::at(min(first / 16 + i, (tiles - 1) / 16) * 16, 0, wide, 0, own);
        w[i] = (Global)p.w + Winograd::at(min(n / 16 + i, (p.K - 1) / 16) * 16, 0, (Stack ? p.T : 1) * wide, 0, own);
    }
    Float8 acc[6][4];
#pragma unroll
    for (int i = 0; i < 24; ++i) acc[i / 4][i % 4] = Float8{};
    const int image = Stack ? plane / p.O : 0, from = (plane - image * p.O) * p.st - p.pt;
    int tap = Stack ? max(0, -from) : 0;
    const int end = Stack ? min(p.T, p.D - from) : 1;  // the taps inside the volume
    if (Stack) {
        x[0] += (image * p.D + from + tap) * step, x[1] += (image * p.D + from + tap) * step;
        w[0] += tap * 96ll * wide, w[1] += tap * 96ll * wide;
    }
#pragma clang loop unroll(disable)
    for (; tap < end; ++tap) {
#pragma clang loop unroll(disable)
        for (int c = 0; c < wide; c += 16) {
#pragma unroll
            for (int i = 0; i < 6; ++i) {
                const Half16 a[2] = {load(w[0] + lane * 16, false), load(w[1] + lane * 16, false)}, b[2] = {load(x[0] + lane * 16, false), load(x[1] + lane * 16, false)};
                w[0] += 256, w[1] += 256, x[0] += 256, x[1] += 256;
#pragma unroll
                for (int k = 0; k < 4; ++k) acc[i][k] = multiply(a[k / 2], b[k % 2], acc[i][k]);
            }
        }
        if (Stack) x[0] += step - 96ll * wide, x[1] += step - 96ll * wide;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const Float8 m[6] = {acc[0][k], acc[1][k], acc[2][k], acc[3][k], acc[4][k], acc[5][k]};
        Float8 y[4];
        Winograd::pixels(m, y);
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[r][k] = y[r];
    }
    Eight near = {}, sum = {}, square = {};  // MOMENTS: of the 8 channels at work, around the first pixel's value: they do not cancel
    float pixels = 0.f;
    Winograd::V mine = {};  // the wave's of channel n + lane / 8 * 16 + high + lane % 8: that value, both sums, the pixels
#pragma clang loop unroll(disable)
    for (int k = 0; k < 4; ++k) {
#pragma unroll
        for (int r = 0; r < 4; ++r) sums[(own * 4 + r) * 32 + t % 32] = acc[r][0];
        sync_shared();
        if (own < 4) {
            const int tile = first + k % 2 * 16 + lane, channel = n + k / 2 * 16 + high, row = (p.C >> 15) + tile / across, image = row / down, to = plane + image;
            const int r = Winograd::pixel(row - image * down, p.dh, own);
            Float8 m[6], y[4];
#pragma unroll
            for (int j = 0; j < 6; ++j) m[j] = sums[(j * 4 + own) * 32 + t % 32];
            Winograd::pixels(m, y);
            const bool some = tile < tiles && channel < p.K && r < p.P;
#pragma clang loop unroll(disable)
            for (int i = 0; i < 4; ++i) {
                const int q = Winograd::pixel(tile % across, p.dw, i);
                float v[8];
                eight(y[0], v);  // by all lanes: they take values from each other
                if (Of == MOMENTS) {
                    const bool in = tile < tiles && r < p.P && q < p.Q;
                    if (k % 2 == 0 && i == 0) {
                        sum = square = Eight{}, pixels = 0.f;
#pragma unroll
                        for (int j = 0; j < 8; ++j) near[j] = __builtin_bit_cast(float, __builtin_amdgcn_permlane16(0u, __builtin_bit_cast(unsigned, v[j]), 0u, 0u, true, false));
                    }
                    pixels += in ? 1.f : 0.f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float d = in ? v[j] - near[j] : 0.f;
                        sum[j] += d, square[j] = fmaf(d, d, square[j]);
                    }
                }
                if (some && q < p.Q) {
                    Columns(p, channel)(p, v);
                    store(e, ((long long)to * p.P + r) * p.Q + q, channel, p.K, v);
                }
                y[0] = y[1], y[1] = y[2], y[2] = y[3];
            }
            if (Of == MOMENTS && k % 2) {
                const Winograd::V all = {own_channel<false>(near, lane), own_channel<true>(sum, lane), own_channel<true>(square, lane), all_lanes(pixels)};
                if (lane / 8 == k / 2) mine = all;
            }
        }
        sync_shared();
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int l = 1; l < 4; ++l) acc[r][l - 1] = acc[r][l];
    }
    if (Of != MOMENTS) return;
    // The four waves' moments of a lane's channel, by wave 0
    SHARED Winograd::V* wave = (SHARED Winograd::V*)smem;
    if (own < 4) wave[t] = mine;
    sync_shared();
    const int channel = n + lane / 8 * 16 + high + lane % 8, run = moments.first + BLOCK_Y((p.K + 31) / 32) - image * p.O * blocks;
    if (own || channel >= p.K) return;
    Winograd::V all = wave[t];
#pragma unroll
    for (int l = 1; l < 4; ++l) {
        const Winograd::V a = wave[t + l * 32];
        const float d = a.x - all.x;
        all.y += fmaf(d, a.w, a.y), all.z += fmaf(d, fmaf(d, a.w, 2.f * a.y), a.z), all.w += a.w;
    }
    moments.to[((long long)image * moments.runs + run) * p.K + channel] = make_float4(all.x, all.y, all.z, all.w);
}

// The products, sums and epilogue of the rows of tiles in p.C (see `STACK`).
template <WinogradOf Of, class E>
static int winograd(Conv const& p, E const& e, int channels, Moments const& moments, cudaStream_t s) {
    const dim3 blocks = GRID((p.K + 31) / 32, ((p.C >> 3 & 4095) * Winograd::tiles(p.Q, p.dw) + 31) / 32 * (Of == MAPS ? 1 : p.N * p.O));
    const bool any = case_of(p, e) == ANY;
    if (Of == MOMENTS && any) return 1;
    if (any) winograd_kernel<Of == MOMENTS ? PLAIN : ANY, Of><<<blocks, 192, 24576, s>>>(p, e, channels, moments);
    else winograd_kernel<PLAIN, Of><<<blocks, 192, 24576, s>>>(p, e, channels, moments);
    return cudaGetLastError() == cudaSuccess ? 0 : 3;
}

static int simds() {  // of the current GPU. HIP counts pairs of compute units, of two SIMDs each: 48 on an RX 7900 XTX
    static int known[64] = {};
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d >= 64) return 192;
    if (!known[d]) {
        int pairs = 0;
        known[d] = hipDeviceGetAttribute(&pairs, hipDeviceAttributeMultiprocessorCount, d) == hipSuccess && pairs ? 4 * pairs : 192;
    }
    return known[d];
}

// The larger the tile, the fewer bytes per product; but it takes enough waves to fill the GPU, and the more channels a wave sums up,
// the longer it waits for them. On an RX 7900 XTX the 157 shapes the limits were fitted to take 4 % more time than with the best of
// 19 layouts (15 to 57 % before `Split`), 53 others 7 %. 15 x 1024 -> 32 channels at 8 x 6, 7 x 7: 314 -> 105 us.
// Large maps with few channels need the tall tiles for 32 outputs: 32 -> 32 channels at 48 x 249 x 371, 3 x 3 x 3: 5.0 -> 3.5 ms.
template <bool Volume>
static int run_tile(Conv p, EpiArgs const& e, cudaStream_t s) {
    const long long rows = (long long)p.N * p.O * p.P * p.Q;
    const long long each = (rows + 15) / 16 * ((p.K + 15) / 16) / simds();  // tiles of 16 x 16 per SIMD
    if (p.K <= 16) {
        if (each < 2 || p.C >= 256) return run<Split<1, 1, 8, Volume>>(p, e, s);
        if (p.C <= 32) return run<Alone<4, 1, Volume>>(p, e, s);
        return p.C <= 64 ? run<Split<4, 1, 4, Volume>>(p, e, s) : run<Split<4, 1, 8, Volume>>(p, e, s);
    }
    // A row of the filter reads consecutive values: one tap. Not where the last one reaches beyond the map's right edge (`fvm_deconv`)
    if (p.S > 1 && !p.pw && p.dw == 1 && p.ldx == p.C && (p.Q - 1) * p.sw + p.S <= p.W) p.C *= p.S, p.S = 1;
    if (p.K <= 32) {
        if (each < 3) return run<Split<1, 2, 8, Volume>>(p, e, s);
        if (each >= 80 && p.T * p.R * p.S > 1) {
            if (p.C <= (Volume ? 48 : 40)) return run<Alone<4, 2, Volume>>(p, e, s);
            if (Volume && p.C <= 96) return run<Split<4, 2, 2, Volume>>(p, e, s);
        }
        if (p.C <= 32 || (p.C > 96 && each < 20)) return run<Alone<1, 2, Volume>>(p, e, s);
        return p.C <= 96 ? run<Split<2, 2, 2, Volume>>(p, e, s) : run<Split<2, 2, 4, Volume>>(p, e, s);
    }
    if (each < 3) return each < 2 ? run<Split<1, 2, 8, Volume>>(p, e, s) : run<Split<2, 2, 4, Volume>>(p, e, s);
    const long long weights = (long long)p.K * p.T * p.R * p.S * p.C;
    const bool product = p.T * p.R * p.S == 1;
    if (each < 14) return each >= 6 && weights >= (product ? 800000 : 500000) ? run<Alone<2, 2, Volume>>(p, e, s) : run<Alone<1, 2, Volume>>(p, e, s);
    if (product ? each >= 28 || weights >= 800000 : each >= 40) return run<Shared<2, 2, 2, 2, Volume>>(p, e, s);
    return run<Alone<2, 4, Volume>>(p, e, s);
}

template <bool Dense = true>
static int run_conv(int cfg, Conv p, EpiArgs const& e, cudaStream_t s) {
    const uintptr_t at = uintptr_t(p.x) | uintptr_t(p.bias) | uintptr_t(p.scale) | uintptr_t(p.shift) | uintptr_t(p.w);
    if (p.K % 8 || at % 16) return 1;
    const long long rows = (long long)p.N * p.O * p.P * p.Q;
    if (rows < 1) return 0;  // an empty batch: nothing to compute
    if (cfg & WINOGRAD) {
        const int channels = (cfg >> 12) * 8;
#if defined(VOLUME)
        if (cfg & STACK) return winograd<PLANES>(p, e, channels, {}, s);
#endif
        return winograd<MAPS>(p, e, channels, {}, s);
    }
    if (!p.w) {
        const long long total = rows * (p.K / 8);
        if (case_of(p, e) == ANY) products_kernel<ANY><<<(total + 255) / 256, 256, 0, s>>>(p, e, total);
        else products_kernel<PLAIN><<<(total + 255) / 256, 256, 0, s>>>(p, e, total);
        return cudaGetLastError() == cudaSuccess ? 0 : 3;
    }
    if (p.C % 8 || p.ldx % 8) return 1;
    if (p.T * p.R * p.S == 1 && p.D == p.O && p.H == p.P && p.W == p.Q && !(p.ph | p.pw | p.pt))  // 1 x 1: the pixels as one row
        p.N = p.D = p.O = p.H = p.P = p.sh = p.sw = p.st = 1, p.W = p.Q = int(rows);
#if defined(VOLUME)
    if (p.D * p.O * p.T > 1 || p.pt) return run_tile<true>(p, e, s);
#endif
    return run_tile<false>(p, e, s);
}

#if defined(VOLUME)
// Packed x [N, D, H, W, C] and w [K, T, R, S, C]; g: N, D, H, W, C, K, T, R, S, padding (3), stride (3)
static Conv conv3d(const void* x, const void* w, const int* g, const void* bias, const void* scale = nullptr,
                   const void* shift = nullptr) {
    Conv p = conv2d(x, w, g[0], g[2], g[3], g[4], g[5], g[7], g[8], g[10], g[11], g[13], g[14], bias, scale, shift);
    p.D = g[1], p.T = g[6], p.pt = g[9], p.st = g[12], p.O = out_size(p.D, p.T, p.pt, p.st);
    return p;
}
#endif

template <bool Dense = false>
static int run_gemm(int cfg, int M, int N, int K, const void* x, int lda, const void* w, const void* bias, const void* scale,
                    EpiArgs const& e, cudaStream_t s) {
    Conv p = conv2d(x, w, 1, 1, M, K, N, 1, 1, 0, 0, 1, 1, bias, scale);
    p.ldx = lda;
    return run_conv(cfg, p, e, s);
}
