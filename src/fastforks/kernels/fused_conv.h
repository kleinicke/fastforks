// Tensor-core convolution and GEMM (mma.sync) of fp16 tensors. The including library defines its epilogue:
// `EpiArgs` before the include, `store` after it. It asks for 3-D convs by `VOLUME`. Without a weight
// (`w` null) only the epilogue runs, on products from elsewhere.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <type_traits>

#include "act.h"
#include "tensor_core.h"

using Hf = __half;

// The library's epilogue: finishes and stores v = (sum + bias) * scale + shift, the 8 channels n ... n + 7 (of N) of output row p. It
// loads residuals itself: over all recorded calls as fast as through shared memory.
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
// Finishes the sums of the 8 channels from n on: v = (v + bias) * scale + shift. Most convs have only a bias. Code they do not
// run is out of their way (`__builtin_expect`): for a small conv the instruction cache is cold, 100 instructions cost 0.1 us.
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

// The two sums over K. `Fp16Steps`, for GeForce (half rate with fp32 accumulators): fp16 sums whose rounding errors are kept
// every `step` stages of 32 channels; plain fp16 sums drift with K (10 times the error at K = 5120). `Fp32`: fp32 accumulators.
struct Fp16Steps {};
struct Fp32 {};
static constexpr int ACC32 = 64;  // tile configuration + ACC32: the `Fp32` instead of the `Fp16Steps` sum
static constexpr int EXACT = 128;  // + EXACT: `Fp16Steps` keeps the errors of every stage

struct Divide {  // n / by for 0 <= n < 2^31
    int by, shift = 31;
    unsigned mul = 0;
    constexpr Divide(int by) : by(by) {
        while (1ll << (shift - 31) < by) ++shift;
        mul = unsigned(((1ull << shift) + by - 1) / by);
    }
    DEVICE int operator()(int n) const { return int((unsigned long long)n * mul >> shift); }
};

struct Four { unsigned r[4]; };

DEVICE Four ldsm(unsigned p) {
    Four f;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(f.r[0]), "=r"(f.r[1]), "=r"(f.r[2]), "=r"(f.r[3]) : "r"(p));
    return f;
}
// Fast2Sum: high + low stays exact. `high` stays finite, what passes 65504 stays in `low`: sums beyond 131008 are inf, not NaN.
DEVICE void carry(half2& high, half2& low) {
    const half2 most = __float2half2_rn(65504.f), t = __hmax2(__hmin2(__hadd2(high, low), most), __hneg2(most));
    low = __hsub2(low, __hsub2(t, high));
    high = t;
}

// ---------------------------------------------------------------- one TM x TN tile of the output, by warps of WM x WN
// Per stage of 32 channels: TM pixels of x and TN filters of w go to shared memory, `Stages` stages in flight.
// Turing: always 2 in its 64 KB of shared memory, for two blocks of the smaller tiles, and one in registers (`LATE`).
// `Split`: that many groups of warps compute the whole tile, each for its part of the channels, so that few tiles fill a GPU.
// `Dense`, for C that is no multiple of 32: a stage takes the filter's next 32 weights, of whatever positions, instead of 32
// channels of one position or its last ones and zeros. `Volume`: 3-D convs.
template <class Sum_, bool Volume_, int TM_, int TN_, int WN_ = 32, int Stages_ = 4, int Split_ = 1, int WM_ = 32, bool Dense_ = false>
struct Fused {
    using Sum = Sum_;
    static constexpr int TM = TM_, TN = TN_, WM = WM_, WN = WN_, Stages = LATE ? 3 : Stages_, Split = Split_;
    static constexpr int Slots = Stages - LATE;  // in shared memory
    static constexpr bool Dense = Dense_, Volume = Volume_, Steps = !std::is_same<Sum, Fp32>::value;
    static constexpr int Group = TM / WM * (TN / WN), Threads = Group * Split * 32;
    static constexpr int MM = WM / 16, NN = WN / 16, Frags = 2 * MM * NN;  // a warp's matrix loads and mmas per 16 channels
        static constexpr int Sets = MM * NN > 6 ? 1 : 2;  // of registers for the operands
    static constexpr int PerSM = (MM * NN > 8 ? 256 : 512) / Threads;
    static constexpr int Part = (TM + TN) * 64, Stage = Split * Part, Sums = Split * TM * TN * 4;  // bytes in shared memory
    static constexpr int Bytes = Slots * Stage, Passes = Sums <= Bytes ? 1 : Sums <= 2 * Bytes ? 2 : 4;  // of the epilogue
    static_assert(Sums <= Passes * Bytes, "memory for the epilogue");
    static_assert(!LATE || Bytes <= 64 << 10, "Turing has 64 KB");
    struct Params {
        Conv p;
        EpiArgs e;
        Divide image, column;  // row of the output -> image, row of the image
        Divide strip;  // block -> 8 columns of tiles
        bool pads;  // some positions are outside of the image
        bool l1;    // x through the L1 cache, where neighbouring positions of the filter meet
    };

    // Where a stage's row (64 bytes) and cell of 8 channels (0-3) are. Rows swap their cells so that the 8 threads that read
    // the same cell of 8 rows use 8 different banks. A row stays in one 128-byte line: as two halves its copy takes twice as long.
    DEVICE static int at(int row, int cell) { return row * 64 + 16 * (cell ^ ((row >> 1) & 3)); }
    using Mask = typename std::conditional<Volume, unsigned long long, unsigned>::type;
    static constexpr int Taps = Volume ? 21 : 16;  // of a padded filter per axis
    // A bit for each of `Taps` taps, `step` apart from `at` on, that is outside of 0 ... size - 1.
    DEVICE static Mask beyond(int at, int step, int size) {
        int lo = at < 0 ? -at : 0, hi = size > at ? size - at : 0;
        if (step > 1) lo = (lo + step - 1) / step, hi = (hi + step - 1) / step;
        const Mask one = 1;
        return (one << Taps) - 1 & ~((one << (hi < Taps ? hi : Taps)) - (one << (lo < Taps ? lo : Taps)));
    }
    // A thread copies one cell of `n` rows, a warp whole rows.
    template <int Rows>
    struct Cells {
        static constexpr int n = Rows / (Group * 8);
        static_assert(n >= 1 && n <= 4 && n * Group * 8 == Rows, "cells per thread");
        DEVICE static int row(int t, int i) { return t % (Group * 32) / 4 + i * (Rows / n); }
    };
    using CA = Cells<TM>;
    using CB = Cells<TN>;

    DEVICE static void run(Params const& P, int m, int n, unsigned smem, int warp, float (&acc)[4 * Frags],
                                   Columns& k) {
        Conv const& p = P.p;
        const int t = threadIdx.x, lane = t & 31, cell = t & 3, part = warp / Group;
        smem += part * Part;
        using Cell = uint4;  // 8 channels
        constexpr int bits = 8 * sizeof(Mask);
        const int positions = (Volume ? p.T : 1) * p.R * p.S;
        const int units = Dense ? (positions * p.C + 31) / 32 : positions * ((p.C + 31) / 32), stages = (units + Split - 1) / Split;
        // The next stage to fetch: all positions of the filter for 32 channels, then the next 32, as neighbouring pixels of x hit
        // the L1 cache.
        int pos = Split == 1 ? 0 : part * stages % positions, c = Split == 1 ? 0 : part * stages / positions * 32, to = 0;
        const int pixel = p.ldx / 8, cells = p.C / 8, col = p.dw * pixel, row = p.dh * p.W * pixel, plane = p.H * p.W * pixel;
        // its column, row and plane of the filter; `Dense`: those of the thread's cell, and its channels `z` (of `cells`). Each
        // stage is `dz` of them, `ds` columns and `dr` rows further
        const int first = Dense ? cell / cells : pos, dz = Dense ? 4 % cells : 0, ds = Dense ? 4 / cells % p.S : 1, dr = Dense ? 4 / cells / p.S : 0;
        int z = Dense ? cell % cells : 0;
        int s = !Dense && Split == 1 ? 0 : first % p.S, r = !Dense && Split == 1 ? 0 : first / p.S % p.R, l = Split == 1 ? 0 : pos / p.S / p.R;
        int left = stages;
        // distances in cells: from a position to the next in its row (`near`), from a row's last to the next row's first, from a
        // plane's last to the next plane's first, from the last of all to the first at the next 32 channels
        const int near = dr * row + ds * col + dz, line = near + row - p.S * col, sheet = line + plane - p.R * row;
        const int back = 4 - (Volume ? p.T * plane : plane) + sheet;
        const int w_back = 4 - (positions - 1) * cells;
        const Cell *x[CA::n], *w[CB::n];  // the next cell to fetch
        Mask outside[CA::n];  // `Taps` bits each for the filter's columns, rows and planes; all past the last row
        bool in_k[CB::n];
#pragma unroll
        for (int j = 0; j < CA::n; ++j) {
            const int o = m + CA::row(t, j), image = P.image(o), q = o - image * P.image.by;
            const int pq = Volume ? q % (p.P * p.Q) : q, d = Volume ? q / (p.P * p.Q) * p.st - p.pt : 0;
            const int h = P.column(pq) * p.sh - p.ph, v = (pq - P.column(pq) * p.Q) * p.sw - p.pw;
            x[j] = (const Cell*)p.x + ((((long long)image * (Volume ? p.D : 1) + d) * p.H + h) * p.W + v) * pixel;
            if (Dense) x[j] += r * row + s * col + z;
            else x[j] += cell;
            if (Split > 1) x[j] += (long long)l * plane + (long long)r * row + s * col + c / 8;
            outside[j] = image < p.N ? 0 : ~Mask(0);
            if (image < p.N && P.pads) outside[j] = beyond(v, p.dw, p.W) | beyond(h, p.dh, p.H) << Taps;
            if (image < p.N && P.pads && Volume) outside[j] |= beyond(d, 1, p.D) << 2 * Taps % bits;
        }
#pragma unroll
        for (int j = 0; j < CB::n; ++j) {
            w[j] = (const Cell*)p.w + (long long)(n + CB::row(t, j)) * positions * cells + cell;
            if (Split > 1) w[j] += pos * cells + c / 8;
            in_k[j] = n + CB::row(t, j) < p.K;
        }
        // No branches: ptxas only schedules within a basic block, and a warp waits for each of these operations that no mma
        // overlaps.
        const bool l1 = P.l1;
        // Lambdas around the macros: with `cp16_line` ptxas orders the code of newer cards differently.
        constexpr int copies = CA::n + CB::n;
        CP_LATE(late, copies);
        auto copy_x = [&](int j, unsigned to, const Cell* from, bool ok) { CP_ASYNC_L1(l1, late[j], to, from, ok ? 16 : 0); };
        auto copy_w = [&](int j, unsigned to, const Cell* from, bool ok) { CP_ASYNC_LATE("cg.shared.global.L2::128B", late[j], to, from, ok ? 16 : 0); };
        const unsigned slot = smem + at(CA::row(t, 0), cell);  // row(t, j) is row(t, 0) + a multiple of 8: the same swap
        auto fetch = [&](int j) {  // one of the stage's copies
            const Mask one = 1, need = one << (s & bits - 1) | one << Taps << (r & bits - 1) |
                                       (Volume ? one << (2 * Taps + l & bits - 1) : 0);
            const bool in = Dense ? Volume ? l < p.T : r < p.R : (c + 8 * cell < p.C) & (Split == 1 || left > 0);
            if (j < CA::n)
                copy_x(j, slot + to + j * Group * 512, x[j], in & !(outside[j] & need));
            else
                copy_w(j, slot + to + TM * 64 + (j - CA::n) * Group * 512, w[j - CA::n], in & in_k[j - CA::n]);
        };
        auto fetched = [&]() {
            cp_commit();
            const bool over = Dense && z + dz >= cells;  // into the next position
            const bool s_end = s + ds + over >= p.S, r_end = Dense ? Volume & r + dr + s_end >= p.R : s_end & r + 1 == p.R;
            const bool end = !Dense && (Volume ? pos + 1 == positions : r_end);
            const long long dx = (end ? back : Volume && r_end ? sheet - (s_end ? 0 : row - p.S * col) : s_end ? line : near) + (over ? col - cells : 0);
            const long long dw = Dense ? 4 : end ? w_back : cells;
#pragma unroll
            for (int j = 0; j < CA::n; ++j) x[j] += dx;
#pragma unroll
            for (int j = 0; j < CB::n; ++j) w[j] += dw;
            if (Dense) z += over ? dz - cells : dz;
            s += ds + over - (s_end ? p.S : 0);
            r += dr + s_end - (r_end ? p.R : 0);
            if (Volume) l = end ? 0 : l + r_end, pos = end ? 0 : pos + 1;
            c += end ? 32 : 0;
            if (Split > 1) --left;
        };
        auto next = [](int slot) { return slot == (Slots - 1) * Stage ? 0 : slot + Stage; };
        for (int i = 0; i < Stages - 1; ++i) {  // a loop: code that runs once costs 5 clocks an instruction
#pragma unroll
            for (int j = 0; j < copies; ++j) fetch(j);
            fetched();
            to = next(to);
        }

        const int i8 = lane & 7, j8 = lane >> 3;  // matrix j8 of a load, row i8
        // the first 16 channels of a stage; ^ 32: the others
        const int ma = warp % Group % (TM / WM) * WM + (j8 & 1) * 8 + i8, mb = warp % Group / (TM / WM) * WN + (j8 >> 1) * 8 + i8;
        const unsigned la = smem + at(ma, j8 >> 1), lb = smem + TM * 64 + at(mb, j8 & 1);
        int from = 0;  // the slot of the stage to read
        Four a[Sets * MM], b[Sets * NN];
        auto load_a = [&](int i, int j) { a[i % Sets * MM + j] = ldsm((la ^ (32 * i)) + from + j * 1024); };
        auto load_b = [&](int i, int j) { b[i % Sets * NN + j] = ldsm((lb ^ (32 * i)) + from + j * 1024); };
        auto load = [&](int i) {
#pragma unroll
            for (int j = 0; j < MM; ++j) load_a(i, j);
#pragma unroll
            for (int j = 0; j < NN; ++j) load_b(i, j);
        };
        auto arrive = [&]() {
            cp_wait<Stages - 2>();
            __syncthreads();
        };
        half2 sum[2 * Frags], high[2 * Frags];
#pragma unroll
        for (int j = 0; j < 2 * Frags; ++j) sum[j] = high[j] = __float2half2_rn(0.f);
#pragma unroll
        for (int j = 0; j < 4 * Frags; ++j) acc[j] = 0;
        // The products of half 1 - i of a stage, while half i is on its way to the registers: to a second set of them, with the
        // next stage's copies between the products, or, where registers are short, to the used ones.
        auto multiply = [&](int i) {
            if (i && Sets == 1)
#pragma unroll
                for (int j = 0; j < copies; ++j) fetch(j);
            if (Sets == 2) load(i);
#pragma unroll
            for (int m = 0; m < MM; ++m) {
#pragma unroll
                for (int n = 0; n < 2 * NN; ++n) {
                    const int f = n * MM + m, k = m * 2 * NN + n, set = Sets == 2 ? 1 - i : 0;
                    const Four& am = a[set * MM + m];
                    const unsigned* bn = b[set * NN + n / 2].r + n % 2 * 2;
                    if constexpr (Steps) mma16816(reinterpret_cast<unsigned*>(&sum[2 * f]), am.r, bn[0], bn[1]);
                    else mma16816(&acc[4 * f], am.r, bn[0], bn[1]);
                    if (i && Sets == 2)
#pragma unroll
                        for (int j = k * copies / Frags; j < (k + 1) * copies / Frags; ++j) fetch(j);
                    if (Sets == 1 && m == MM - 1 && n % 2) load_b(i, n / 2);
                }
                if (Sets == 1) load_a(i, m);
            }
        };
        arrive();
        load(0);
        // Steps of 1, 2, 4, 8 stages: 14, 6, 2, 0 % more time, 1.9, 2.2, 2.7, 3.4 times the error of rounding the result
        const int step = !Steps ? 1 << 30 : p.exact ? 1 : (units <= 9 ? 2 : 8) / MMA_ADDS;
        for (int k = 0; k < stages;) {
            const int end = Steps && stages - k > step ? k + step : stages;
            do {
                multiply(1);
                fetched();
                to = from;
                from = next(from);
                if (LATE) to = from;
                arrive();
                multiply(0);
            } while (++k < end);
            if (Steps && k < stages)
#pragma unroll
                for (int j = 0; j < 2 * Frags; ++j) carry(high[j], sum[j]);
        }
        cp_wait_all();
        if (n + channel(t) < p.K) k = Columns(p, n + channel(t));
        if constexpr (Steps) {  // braces: see `run_tile`
#pragma unroll
            for (int j = 0; j < 4 * Frags; ++j) {
                half2 h = high[j / 2], l = sum[j / 2];
                acc[j] = j % 2 ? __half2float(h.y) + __half2float(l.y) : __half2float(h.x) + __half2float(l.x);
            }
        }
    }

    DEVICE static int channel(int t) { return t % (TN / 8) * 8; }  // the first of a thread's 8 in the epilogue

    // From the fragments of the mmas, through shared memory, to 8 channels of a row per thread.
    DEVICE static void finish(Conv const& p, EpiArgs const& e, int M, int N, int m, int n, float* smem, int warp,
                                      const float (&acc)[4 * Frags], Columns const& k) {
        constexpr int rows = TM / Passes, blocks = TN / 8;  // of a pass
        static_assert(rows * blocks % Threads == 0 && Threads % blocks == 0, "a thread has 8 channels of some rows");
        const int t = threadIdx.x, lane = t & 31, part = warp / Group, c = n + channel(t);
        const int wm = warp % Group % (TM / WM) * WM, wn = warp % Group / (TM / WM) * WN;  // the warp's first row, channel
        // 8 channels of a row; rows swap them so that the threads of an access use all banks
        auto at = [&](int part, int r, int block) { return smem + (part * rows + r) * TN + (block ^ (r & (blocks % 4 ? 1 : 3))) * 8; };
#pragma unroll
        for (int pass = 0; pass < Passes; ++pass) {  // rows 0-15 and every 16 * Passes further, then rows 16-31 ...
            auto row = [&](int i) {
                const int r = t / blocks + i * (Threads / blocks);
                return m + r % 16 + (r / 16 * Passes + pass) * 16;
            };
            __syncthreads();
#pragma unroll
            for (int j = 0; j < 2 * Frags; ++j) {
                const int fm = j / 2 % MM, r = wm + fm * 16 + j % 2 * 8 + lane / 4;
                if (fm % Passes != pass) continue;
                float* to = at(part, r / 16 / Passes * 16 + r % 16, wn / 8 + j / 2 / MM) + lane % 4 * 2;
                *reinterpret_cast<float2*>(to) = make_float2(acc[2 * j], acc[2 * j + 1]);
            }
            __syncthreads();
            for (int i = 0; i < rows * blocks / Threads; ++i) {
                const int r = row(i);
                if (r >= M || c >= N) continue;
                float v[8];
#pragma unroll
                for (int g = 0; g < Split; ++g) {
                    const float4* f = reinterpret_cast<const float4*>(at(g, t / blocks + i * (Threads / blocks), t % blocks));
                    const float4 l = f[0], h = f[1];
                    const float s[8] = {l.x, l.y, l.z, l.w, h.x, h.y, h.z, h.w};
#pragma unroll
                    for (int j = 0; j < 8; ++j) v[j] = g ? v[j] + s[j] : s[j];
                }
                k(p, v);
                store(e, r, c, N, v);
            }
        }
    }
};

// The registers of an SM (64 K) for two 128x128 tiles, 128 a thread. nvcc takes up to 224 by itself, then a single tile fits
// and the SM idles while it starts and finishes (15 % slower depth networks).
template <class F>
__global__ void __launch_bounds__(F::Threads, F::PerSM) fused_kernel(typename F::Params const P) {
    // 8 tiles with the same rows of x after each other. No empty blocks: they would keep SMs from others.
    const int strip = P.strip(blockIdx.x), i = blockIdx.x - strip * P.strip.by, left = (P.p.K + F::TN - 1) / F::TN - strip * 8;
    const int wide = left < 8 ? left : 8, m = i / wide * F::TM, n = (strip * 8 + i % wide) * F::TN, warp = threadIdx.x / 32;
    extern __shared__ __align__(128) char smem[];
    float acc[4 * F::Frags];
    Columns k;
    F::run(P, m, n, (unsigned)__cvta_generic_to_shared(smem), warp, acc, k);
    F::finish(P.p, P.e, P.p.N * P.image.by, P.p.K, m, n, reinterpret_cast<float*>(smem), warp, acc, k);
}

// cudaFuncSetAttribute is per device: remember the dynamic smem size set for each (kernel, device).
static bool smem_attr(const void* f, int smem, int* done) {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d >= 64) return false;
    if (done[d] >= smem) return true;
    if (cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return false;
    done[d] = smem;
    return true;
}

template <class F>
static int run(Conv const& p, EpiArgs const& e, cudaStream_t st) {
    const int rows = p.N * p.O * p.P * p.Q, gm = (rows + F::TM - 1) / F::TM, gn = (p.K + F::TN - 1) / F::TN;
    if (rows < 1) return 0;  // an empty batch: nothing to compute
    typename F::Params P{p, e, p.O * p.P * p.Q, p.Q, 8 * gm};
    auto pads = [](int in, int out, int taps, int pad, int stride, int step) {
        return pad || (out - 1) * stride + (taps - 1) * step >= in;
    };
    P.pads = pads(p.H, p.P, p.R, p.ph, p.sh, p.dh) || pads(p.W, p.Q, p.S, p.pw, p.sw, p.dw) || pads(p.D, p.O, p.T, p.pt, p.st, 1);
    // Two tiles are 2-4 % slower with it: 128x64, and 128x32 from about a block per SM
    P.l1 = p.T * p.R * p.S > 1 && (p.C % 32 || !(F::TM == 128 && (F::TN == 64 || (F::TN == 32 && p.C > 32 && gm * gn >= 36))));
    if (p.C % 8 || p.K % 8 || (uintptr_t(p.x) | uintptr_t(p.w) | uintptr_t(p.bias) | uintptr_t(p.scale) | uintptr_t(p.shift)) % 16 || (P.pads && (p.T > F::Taps || p.R > F::Taps || p.S > F::Taps))) return 1;
    static int attr[64] = {};
    const int bytes = F::Stage * (smem_limit() < 99 << 10 ? 2 : F::Stages);  // Turing: `Slots` = 2
    if (!smem_attr((const void*)fused_kernel<F>, bytes, attr)) return 2;
    fused_kernel<F><<<gm * gn, F::Threads, bytes, st>>>(P);
    return cudaGetLastError() == cudaSuccess ? 0 : 3;
}

// The epilogue alone, 8 channels of a row per thread: x holds the packed sums [rows, K] of cuBLAS or cuDNN (`_gemm.products`).
template <class E>
__global__ void products_kernel(Conv const p, E const e, long long total) {
    const long long i = blockIdx.x * 256ll + threadIdx.x, row = i / (p.K / 8);
    const int n = int(i % (p.K / 8)) * 8;
    if (i >= total) return;
    float v[8] = {};
    add(v, at8(p.x + i * 8));
    Columns(p, n)(p, v);
    store(e, row, n, p.K, v);
}

// `Dense` stages pay: they save a tenth of them, which is what their bookkeeping costs. A stage's positions have to be at most
// one image of the filter.
static bool dense(Conv const& p) {
    const int taps = p.T * p.R * p.S;
    return p.R * p.S * p.C >= 32 && 11 * ((taps * p.C + 31) / 32) < 10 * taps * ((p.C + 31) / 32);
}

// `kernels/_gemm.py` picks the tile, with the same rule for dense stages. Templates, so that a library only holds what it calls:
// dense stages are only for filters of several taps.
template <class Sum, bool Volume, bool Dense>
static int run_tile(int cfg, Conv const& p, EpiArgs const& e, cudaStream_t s) {
    if constexpr (Dense) {  // braces: without them nvcc with MSVC drops the rest of the function, and so its kernels
        if (dense(p)) switch (cfg) {
            case 2: return run<Fused<Sum, Volume, 128, 64, 32, 4, 1, 32, true>>(p, e, s);
            case 3: return run<Fused<Sum, Volume, 64, 64, 32, 4, 1, 32, true>>(p, e, s);
            case 4: return run<Fused<Sum, Volume, 128, 32, 32, 3, 1, 32, true>>(p, e, s);
            case 12: return run<Fused<Sum, Volume, 192, 48, 48, 3, 1, 32, true>>(p, e, s);
            case 13: return run<Fused<Sum, Volume, 192, 96, 48, 4, 1, 32, true>>(p, e, s);
            case 14: return run<Fused<Sum, Volume, 64, 16, 16, 3, 1, 32, true>>(p, e, s);
        }
    }
    switch (cfg) {
        case 0: return run<Fused<Sum, Volume, 128, 128, 64, 3>>(p, e, s);
        case 1: return run<Fused<Sum, Volume, 64, 128>>(p, e, s);
        case 2: return run<Fused<Sum, Volume, 128, 64>>(p, e, s);
        case 3: return run<Fused<Sum, Volume, 64, 64>>(p, e, s);
        case 4: return run<Fused<Sum, Volume, 128, 32, 32, 3>>(p, e, s);
        case 5: return run<Fused<Sum, Volume, 32, 64, 32, 4, 2>>(p, e, s);
        case 6: return run<Fused<Sum, Volume, 32, 32, 32, 5, 4>>(p, e, s);
        case 7: return run<Fused<Fp32, Volume, 64, 256, 64, 3>>(p, e, s);  // only for cards with fp32 sums
        case 8: return run<Fused<Sum, Volume, 128, 256, 64, 3, 1, 64>>(p, e, s);
        case 12: return run<Fused<Sum, Volume, 192, 48, 48, 3>>(p, e, s);
        case 13: return run<Fused<Sum, Volume, 192, 96, 48, 4>>(p, e, s);
        case 14: return run<Fused<Sum, Volume, 64, 16, 16, 3>>(p, e, s);
#if defined(__aarch64__)  // Jetson Orin
        case 9: return run<Fused<Sum, Volume, 128, 128, 64, 3, 1, 64>>(p, e, s);
        case 10: return run<Fused<Sum, Volume, 64, 128, 64>>(p, e, s);
        case 11: return run<Fused<Sum, Volume, 256, 128, 64, 3, 1, 64>>(p, e, s);
#endif
    }
    return -1;
}

template <bool Dense = true>
static int run_conv(int cfg, Conv p, EpiArgs const& e, cudaStream_t s) {
    if (!p.w) {
        if (p.K % 8 || (uintptr_t(p.x) | uintptr_t(p.bias) | uintptr_t(p.scale) | uintptr_t(p.shift)) % 16) return 1;
        const long long total = (long long)p.N * p.O * p.P * p.Q * (p.K / 8);
        if (total) products_kernel<EpiArgs><<<(total + 255) / 256, 256, 0, s>>>(p, e, total);
        return cudaGetLastError() == cudaSuccess ? 0 : 3;
    }
    p.exact = cfg & EXACT;
    cfg &= EXACT - 1;
#if defined(VOLUME)
    if (p.T == 1 && !p.pt && p.st == 1) p.N *= p.D, p.D = p.O = 1;  // the planes are images
    if (p.D * p.O * p.T > 1 || p.pt || p.R > 16 || p.S > 16) return cfg >= ACC32 ? run_tile<Fp32, true, Dense>(cfg - ACC32, p, e, s) : run_tile<Fp16Steps, true, Dense>(cfg, p, e, s);
#endif
    return cfg >= ACC32 ? run_tile<Fp32, false, Dense>(cfg - ACC32, p, e, s) : run_tile<Fp16Steps, false, Dense>(cfg, p, e, s);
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
    return run_conv<Dense>(cfg, p, e, s);
}
