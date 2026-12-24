// 3x3x3 convolution of fp16 volumes with stride 1 and few input channels: a block copies a brick of voxels with its border to
// shared memory and computes all 27 taps from there, 2.3 voxels fetched per voxel of the output instead of 27 (`fused_conv.h`).
// On the way in it can normalize the input, on the way out it can sum the moments for the next instance norm.
#pragma once
#include "fused_conv.h"

struct Volume {  // the input: one volume of C channels or two that are concatenated, C[0] + C[1]
    const Hf* x[2];
    const float2* scale[2];  // [N, C]: x * scale.x + scale.y, then a leaky ReLU (slope <= 1), before the convolution; null: x itself
    float slope[2];
    int C[2], D[2];  // channels; planes from an image to the next
    int up[3];       // x[0] may hold cells of (1 << up) voxels, [N, D >> up, H >> up, W >> up, cell, C]: an upsampling before its scatter
};
// y[N, O, H, W, K] = act((x[N, D, H, W, C] * w[K, 3, 3, 3, C] + bias) * scale + shift + res), `after`: relu(act(...) + res): the planes
// first .. first + O of D, zeros around the volume
struct BrickConv {
    Volume x;
    const Hf *w, *bias;
    const float *scale, *shift;
    const Hf* res;
    Hf* y;
    float4* moments;  // [N, runs, K] or null; of a run of tiles: some value v, the sums of y - v and (y - v)^2, the number of voxels
    int N, D, H, W, C, K, O, first, act, after;
    int stages, run, runs;  // 16 channels each; tiles a block computes one after the other; runs per image
};

// A tile: 4 x 8 x 8 voxels, a warp has 4 rows of 8, and TN of the K channels. `Eight`: C = 8, a product takes two taps.
template <class Sum, bool Eight, int TN>
struct Brick {
    static constexpr int Warps = 8, Threads = Warps * 32, PerSM = Eight ? TN == 8 ? 4 : TN == 16 ? 3 : 2 : TN == 8 ? 2 : 1;
    static constexpr int Row = 10, Plane = Row * 10, Border = Plane * 6;  // voxels with the border
    static constexpr int Cells = Eight ? 1 : 2;  // of 8 channels in a stage
    static constexpr int Taps = Eight ? 28 : 27, Units = Taps * Cells, Filter = Units + 1, Steps = Units / 2;  // odd: no bank conflicts
    static constexpr int X = Border * Cells * 16, W = Filter * TN * 16;  // bytes of a stage's voxels and weights
    static constexpr int Pieces = (Border * Cells + Threads - 1) / Threads, Late = Steps - 2 * Pieces;  // copies per thread, the step to normalize them
    static constexpr bool Steps16 = !std::is_same<Sum, Fp32>::value;
    static constexpr int Together = Eight ? 3 : 9;  // products until their fp16 sum's rounding errors are kept
    static constexpr int bytes(int stages) { return stages * (W + 128) + 2 * X + TN * 4; }  // + the channels' scales and the moments' shift
    static constexpr int tap(int k) { return k < 27 ? k / 9 * Plane + k / 3 % 3 * Row + k % 3 : 0; }
    static constexpr int voxel(int i) { return i / (TN / 4) * 2 + i % 2; }
    static constexpr int eighth(int i) { return i / 2 % (TN / 8) * 8; }
    struct Tile { int z, y, x; };

    DEVICE static void run(BrickConv const& p) {
        extern __shared__ __align__(128) char smem[];
        const int t = threadIdx.x, lane = t & 31, half = lane >> 4, S = p.stages;
        const int tw = (p.W + 7) / 8, th = (p.H + 7) / 8, td = (p.O + 3) / 4, blocks = (p.K + TN - 1) / TN;
        const int rest = blockIdx.x / blocks, k0 = (blockIdx.x - rest * blocks) * TN, n = rest / p.runs;
        const int first = (rest - n * p.runs) * p.run, tiles = min(p.run, tw * th * td - first);
        const unsigned w0 = (unsigned)__cvta_generic_to_shared(smem), x0 = w0 + S * W;
        float2* scale = reinterpret_cast<float2*>(smem + S * W + 2 * X);
        float* shift = reinterpret_cast<float*>(scale + S * 16);
        const bool norm = p.x.scale[0] || p.x.scale[1];
        for (int c = t; c < p.C && norm; c += Threads) {
            const int i = c >= p.x.C[0];
            scale[c] = p.x.scale[i] ? p.x.scale[i][n * p.x.C[i] + c - i * p.x.C[0]] : make_float2(1.f, 0.f);
        }
        for (int i = t; i < S * Units * TN; i += Threads) {  // the weights: a filter's stage is one row
            const int u = i % Units, k = i / Units % TN, s = i / Units / TN, l = u / Cells, c = (s * Cells + u % Cells) * 8;
            cp16_line(w0 + s * W + (k * Filter + u) * 16, p.w + ((long long)(k0 + k) * 27 + l) * p.C + c, l < 27 & k0 + k < p.K & c < p.C);
        }
        auto place = [&](int i) {
            const int zy = i / tw, z = zy / th;
            return Tile{z * 4, (zy - z * th) * 8, (i - zy * tw) * 8};
        };
        // A thread copies the same 8 channels of `Pieces` voxels, then normalizes those in the volume.
        bool in[Pieces];
        auto fetch = [&](int j, Tile b, int s, int slot, bool ok) {
            const int i = t + j * Threads, v = i / Cells, c = (s * Cells + t % Cells) * 8, k = c >= p.x.C[0];
            const int z = p.first + b.z + v / Plane - 1, y = b.y + v % Plane / Row - 1, x = b.x + v % Row - 1;
            const int uz = k ? 0 : p.x.up[0], uy = k ? 0 : p.x.up[1], ux = k ? 0 : p.x.up[2];
            const int cell = ((z & (1 << uz) - 1) << uy | y & (1 << uy) - 1) << ux | x & (1 << ux) - 1;
            const long long at = (((((long long)n * p.x.D[k] + z >> uz) * (p.H >> uy) + (y >> uy)) * (p.W >> ux) + (x >> ux)) << uz + uy + ux) + cell;
            in[j] = ok & v < Border & c < p.C & (unsigned)z < (unsigned)p.D & (unsigned)y < (unsigned)p.H & (unsigned)x < (unsigned)p.W;
            if (v < Border) cp16_line(x0 + slot * X + (t % Cells * Border + v) * 16, p.x.x[k] + at * p.x.C[k] + c - k * p.x.C[0], in[j]);
        };
        auto normalize = [&](int j, int s, int slot) {
            const int v = (t + j * Threads) / Cells, c = (s * Cells + t % Cells) * 8;
            const float4* a = reinterpret_cast<const float4*>(scale + c);
            const float slope = p.x.slope[c >= p.x.C[0]];
            uint4* at = reinterpret_cast<uint4*>(smem + S * W + slot * X + (t % Cells * Border + (v < Border ? v : 0)) * 16);
            uint4 x = *at;
            half2* h = reinterpret_cast<half2*>(&x);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __half22float2(h[k]);
                f.x = fmaf(f.x, a[k].x, a[k].y), f.y = fmaf(f.y, a[k].z, a[k].w);
                h[k] = __floats2half2_rn(fmaxf(f.x, f.x * slope), fmaxf(f.y, f.y * slope));
            }
            if (in[j]) *at = x;
        };
        Tile now = place(first), next = now;
#pragma unroll
        for (int j = 0; j < Pieces; ++j) fetch(j, now, 0, 0, true);
        if (norm) {
            cp_wait_all();
            __syncthreads();  // `scale`
#pragma unroll
            for (int j = 0; j < Pieces; ++j) normalize(j, 0, 0);
        }

        const int row = (t >> 5) * 4 + (lane >> 3 & 1);  // rows of 8 voxels: 8 in a plane
        int vox[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) vox[i] = (row + i * 2) / 8 * Plane + (row + i * 2) % 8 * Row + (lane & 7) + (Eight ? 0 : half * Border);
        const int filter = TN == 8 ? (lane & 7) * Filter + (lane >> 3) : (half * 8 + (lane & 7)) * Filter + (lane >> 3 & 1);
        const int c0 = k0 + lane % 4 * 2;
        half2 low[TN / 2], high[TN / 2];  // the products': `voxel` of the thread's 4, `eighth` + 0, 1 of the channels from c0 on
        float acc[TN], sum[TN / 4], square[TN / 4], from[TN / 4];
        int voxels = 0;
#pragma unroll
        for (int j = 0; j < TN / 4; ++j) sum[j] = square[j] = from[j] = 0.f;
        for (int q = 0; q < tiles * S; ++q) {
            const int s = q % S, s1 = s + 1 == S ? 0 : s + 1;
            if (!s)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[j] = 0.f, low[j / 2] = high[j / 2] = __float2half2_rn(0.f);
            now = next;
            if (!s1) next = place(first + q / S + 1);
            cp_wait_all();
            __syncthreads();
            const unsigned xs = x0 + (q & 1) * X, ws = w0 + s * W + filter * 16;
            Four b;
#pragma unroll
            for (int u = 0; u < Steps; ++u) {
                Four a[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) a[i] = ldsm(xs + (vox[i] + (!Eight ? tap(u) : half ? tap(2 * u + 1) : tap(2 * u))) * 16);
                if (u % 2 == 0 && u < 2 * Pieces) fetch(u / 2, next, s1, ~q & 1, q + 1 < tiles * S);
                if (u == Late && norm) cp_wait_all();
                if (u >= Late && (u - Late) % 2 == 0 && norm) normalize((u - Late) / 2, s1, ~q & 1);
#pragma unroll
                for (int j = 0; j < (TN + 8) / 16; ++j) {
                    if (TN > 8 || u % 2 == 0) b = ldsm(ws + (2 * u + j * 16 * Filter) * 16);
#pragma unroll
                    for (int m = 0; m < 4; ++m) {  // rows of 16 voxels x 8 channels
                        const int f = (m / 2 * TN / 8 + j * 2 + m % 2);
                        if (TN == 8 && m % 2) continue;
                        const unsigned* r = b.r + (TN == 8 ? u % 2 : m % 2) * 2;
                        if constexpr (Steps16) mma16816(reinterpret_cast<unsigned*>(&low[f * 2]), a[m / 2].r, r[0], r[1]);
                        else mma16816(&acc[f * 4], a[m / 2].r, r[0], r[1]);
                    }
                }
                if (Steps16 && (u % Together == Together - 1 || u == Steps - 1))
#pragma unroll
                    for (int j = 0; j < TN / 2; ++j) carry(high[j], low[j]);
            }
            if (s1) continue;
            // The thread's results: 2 channels of every 8 for its 4 voxels. No branch per value: there are few warps to fill in.
            half2 out[TN / 2];
            bool ok[TN / 2];
            long long at[4];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int r = (t >> 5) * 4 + m, z = now.z + r / 8, y = now.y + r % 8, x = now.x + lane / 4;
                at[m] = ((((long long)n * p.O + z) * p.H + y) * p.W + x) * p.K + c0;
#pragma unroll
                for (int i = 0; i < TN / 2; ++i)
                    if (voxel(i) == m) ok[i] = z < p.O & y < p.H & x < p.W & c0 + eighth(i) < p.K;
            }
            if (Steps16 && !p.bias && !p.scale && !p.shift && !p.res && !p.act)
#pragma unroll
                for (int i = 0; i < TN / 2; ++i) out[i] = __hadd2(high[i], low[i]);
            else {
                auto add = [&](int i, half2 h) { acc[2 * i] += __half2float(h.x), acc[2 * i + 1] += __half2float(h.y); };
                if (Steps16)
#pragma unroll
                    for (int i = 0; i < TN / 2; ++i) add(i, high[i]), add(i, low[i]);
                if (p.bias)
#pragma unroll
                    for (int i = 0; i < TN / 2; ++i) if (ok[i]) add(i, *reinterpret_cast<const half2*>(p.bias + c0 + eighth(i)));
                if (__builtin_expect(p.scale || p.shift, 0))
#pragma unroll
                    for (int i = 0; i < TN; ++i) {
                        const int k = c0 + eighth(i / 2) + i % 2;
                        if (ok[i / 2]) acc[i] = fmaf(acc[i], p.scale ? p.scale[k] : 1.f, p.shift ? p.shift[k] : 0.f);
                    }
                auto residual = [&] {
#pragma unroll
                    for (int i = 0; i < TN / 2; ++i) if (ok[i]) add(i, *reinterpret_cast<const half2*>(p.res + at[voxel(i)] + eighth(i)));
                };
                if (p.res && !p.after) residual();
                activate(acc, p.act);
                if (__builtin_expect(p.after, 0)) {
                    residual();
#pragma unroll
                    for (int i = 0; i < TN; ++i) acc[i] = fmaxf(acc[i], 0.f);
                }
#pragma unroll
                for (int i = 0; i < TN / 2; ++i) out[i] = __floats2half2_rn(acc[2 * i], acc[2 * i + 1]);
            }
#pragma unroll
            for (int i = 0; i < TN / 2; ++i) if (ok[i]) *reinterpret_cast<half2*>(p.y + at[voxel(i)] + eighth(i)) = out[i];
            if (!p.moments) continue;
            if (q == s) {  // the first voxel's values, close to the mean: the moments around them do not cancel
                if (t < 4)
#pragma unroll
                    for (int j = 0; j < TN / 8; ++j) *reinterpret_cast<float2*>(shift + j * 8 + t * 2) = __half22float2(out[2 * j]);
                __syncthreads();
#pragma unroll
                for (int j = 0; j < TN / 4; ++j) from[j] = shift[j / 2 * 8 + lane % 4 * 2 + j % 2];
            }
#pragma unroll
            for (int i = 0; i < TN; ++i) {
                const int j = eighth(i / 2) / 4 + i % 2;
                const float d = ok[i / 2] ? __half2float(i % 2 ? out[i / 2].y : out[i / 2].x) - from[j] : 0.f;
                sum[j] += d, square[j] = fmaf(d, d, square[j]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) voxels += ok[i / 2 * (TN / 4) + i % 2];
        }
        if (!p.moments) return;
        float4* part = reinterpret_cast<float4*>(smem);  // of a thread and one of its channels
        __syncthreads();
#pragma unroll
        for (int j = 0; j < TN / 4; ++j) part[t * (TN / 4) + j] = make_float4(from[j], sum[j], square[j], voxels);
        __syncthreads();
        if (t >= TN || k0 + t >= p.K) return;
        float4 all = part[t % 8 / 2 * (TN / 4) + t / 8 * 2 + t % 2];
        for (int i = t % 8 / 2 + 4; i < Threads; i += 4) {
            const float4 a = part[i * (TN / 4) + t / 8 * 2 + t % 2];
            all.y += a.y, all.z += a.z, all.w += a.w;
        }
        p.moments[((long long)n * p.runs + (rest - n * p.runs)) * p.K + k0 + t] = all;
    }
};

template <class F>
__global__ void __launch_bounds__(F::Threads, F::PerSM) brick_kernel(BrickConv const p) { F::run(p); }

// scale [N, K]: scale and shift of an instance norm with weight and bias w, b [K] from the moments of the volumes
__global__ void __launch_bounds__(256) brick_norm(const float4* __restrict__ moments, float2* __restrict__ scale, const Hf* __restrict__ w,
                                                  const Hf* __restrict__ b, int runs, int K, float eps) {
    __shared__ float3 part[8][32];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, c = blockIdx.x * 32 + lane;
    moments += (long long)blockIdx.y * runs * K + min(c, K - 1);
    const float from = moments->x;
    float3 all = {0, 0, 0};
    for (int i = warp; i < runs; i += 8) {
        const float4 a = moments[(long long)i * K];
        const float d = a.x - from;
        all.x += fmaf(d, a.w, a.y), all.y += fmaf(d, fmaf(d, a.w, 2.f * a.y), a.z), all.z += a.w;
    }
    part[warp][lane] = all;
    __syncthreads();
    if (warp || c >= K) return;
#pragma unroll
    for (int i = 1; i < 8; ++i) all.x += part[i][lane].x, all.y += part[i][lane].y, all.z += part[i][lane].z;
    const float mean = all.x / all.z, s = __half2float(w[c]) * rsqrtf(fmaxf(all.y / all.z - mean * mean, 0.f) + eps);
    scale[(long long)blockIdx.y * K + c] = make_float2(s, fmaf(-(from + mean), s, __half2float(b[c])));
}

// The filters a block computes: 32, 16 or 8; 0: does not fit into shared memory. Sets the stages and the runs.
static int brick_plan(BrickConv& p) {
    p.C = p.x.C[0] + p.x.C[1];
    if (p.x.C[0] % 8 || p.x.C[1] % 8 || p.K % 8 || !p.C || (p.after && !p.res)) return 0;
    const bool eight = p.C == 8;
    const int S = p.stages = (p.C + 15) / 16, tiles = ((p.W + 7) / 8) * ((p.H + 7) / 8) * ((p.O + 3) / 4);
    int d = 0, sms = 1, best = 0;
    if (cudaGetDevice(&d) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, d) != cudaSuccess) return 0;
    float least = INFINITY;
    const int limit = smem_limit();
    auto consider = [&](int TN, int bytes, int per, float clocks) {  // measured, of an SM and tile (RTX 5060 Ti); a run starts in `start`
        if (bytes > limit || (TN > 8 && p.K <= TN / 2)) return;
        const int blocks = p.N * ((p.K + TN - 1) / TN), slots = sms * per;
        const float start = eight ? 700 : 3500;
        for (int r = 1; r <= 8; ++r) {
            const int run = max(1, (tiles * blocks + slots * r - 1) / (slots * r)), runs = (tiles + run - 1) / run;
            const float cost = (runs * blocks + slots - 1) / slots * per * (run * clocks + start);
            if (cost < least) least = cost, best = TN, p.run = run, p.runs = runs;
        }
    };
#define BRICK(TN, CLOCKS8, CLOCKS)                                                               \
    if (eight) consider(TN, Brick<Fp32, true, TN>::bytes(S), Brick<Fp32, true, TN>::PerSM, CLOCKS8); \
    else consider(TN, Brick<Fp32, false, TN>::bytes(S), S > 1 ? 1 : Brick<Fp32, false, TN>::PerSM, S * CLOCKS);
    BRICK(8, 2050, 4000)
    BRICK(16, 3250, 5700)
    BRICK(32, 5700, 9700)
#undef BRICK
    return best;
}

template <class Sum, bool Eight, int TN>
static int brick_launch(BrickConv const& p, cudaStream_t st) {
    using F = Brick<Sum, Eight, TN>;
    static int attr[64] = {};
    const int smem = F::bytes(p.stages);
    if (!smem_attr((const void*)brick_kernel<F>, smem, attr)) return 2;
    brick_kernel<F><<<p.N * p.runs * ((p.K + TN - 1) / TN), F::Threads, smem, st>>>(p);
    return cudaGetLastError() == cudaSuccess ? 0 : 3;
}
template <class Sum>
static int brick_conv(BrickConv p, cudaStream_t st) {
    const int TN = brick_plan(p);
    if (!TN) return 1;
    if (!(p.N * p.runs)) return 0;  // an empty batch or no planes: nothing to compute
    if (p.C == 8) return TN == 8 ? brick_launch<Sum, true, 8>(p, st) : TN == 16 ? brick_launch<Sum, true, 16>(p, st) : brick_launch<Sum, true, 32>(p, st);
    return TN == 8 ? brick_launch<Sum, false, 8>(p, st) : TN == 16 ? brick_launch<Sum, false, 16>(p, st) : brick_launch<Sum, false, 32>(p, st);
}
