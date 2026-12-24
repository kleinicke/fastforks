// Fused bilinear resize (+ per-pixel argmax) of low-resolution segmentation scores, one or two resize steps composed.
//
// Each step is PyTorch's `upsample_bilinear2d` with align_corners=False and no explicit scale (source index
// max((dst + 0.5) * in / out - 0.5, 0), second tap clamped at the border, identity at equal size). Two steps
// (scores h x w -> M x N -> H x W, e.g. mmseg: network input size, then image size) compose into up to 3 consecutive
// source rows / columns per output pixel when the first step does not shrink (h <= M, w <= N; the caller checks).
// The math is fp32 in a fixed order (explicit fmaf / __fmul_rn), shared by `up_*` (resized scores) and
// `up_argmax_*` (their argmax), so the labels-only call is exactly the argmax of the logits call.
// scores: [B, C, h, w] with element strides (sb, sc, sy, sx) (NCHW or NHWC views); fp16 (`_h`) or fp32 (`_f`).
#include <cuda_fp16.h>
#include <stdint.h>

struct Taps {
    int i[3];
    float w[3];
};

__device__ __forceinline__ void step(int o, int in, int out, int& i0, int& i1, float& l1) {
    if (in == out) {
        i0 = i1 = o;
        l1 = 0.f;
        return;
    }
    float r = (float)in / (float)out;
    float src = fmaxf(__fmul_rn(r, (float)o + 0.5f) - 0.5f, 0.f);
    i0 = (int)src;
    i1 = i0 + (i0 < in - 1);
    l1 = fminf(fmaxf(src - (float)i0, 0.f), 1.f);
}

// taps of output index o: in -> mid, of which the first `part` go on -> out (steps == 2), or in -> mid (steps == 1)
__device__ __forceinline__ Taps taps(int o, int in, int mid, int part, int out, int steps) {
    Taps t;
    if (steps == 1) {
        int i0, i1;
        float l1;
        step(o, in, mid, i0, i1, l1);
        t.i[0] = i0;
        t.i[1] = i1;
        t.i[2] = i1;
        t.w[0] = 1.f - l1;
        t.w[1] = i1 == i0 ? 0.f : l1;
        t.w[2] = 0.f;
        if (i1 == i0) t.w[0] = 1.f;  // both taps on one row: weights sum to 1 there
        return t;
    }
    int m0, m1;
    float a1;
    step(o, part, out, m0, m1, a1);
    float a0 = 1.f - a1;
    int p0, p1, q0, q1;
    float b1, c1;
    step(m0, in, mid, p0, p1, b1);
    step(m1, in, mid, q0, q1, c1);
    float w[3] = {0.f, 0.f, 0.f};
    // same order of additions for every pixel: (m0, tap 0), (m0, tap 1), (m1, tap 0), (m1, tap 1)
    w[0] = __fmul_rn(a0, 1.f - b1);
    w[p1 - p0] = __fadd_rn(w[p1 - p0], __fmul_rn(a0, b1));
    w[q0 - p0] = __fadd_rn(w[q0 - p0], __fmul_rn(a1, 1.f - c1));
    w[q1 - p0] = __fadd_rn(w[q1 - p0], __fmul_rn(a1, c1));
    // a row PyTorch's two resizes never read (weight 0) loads row p0 instead: NaN / inf there stays out, as in PyTorch
    bool used[3] = {true, p1 != p0 || q0 == p0 + 1 || q1 == p0 + 1, q0 == p0 + 2 || q1 == p0 + 2};
    for (int k = 0; k < 3; ++k) {
        t.i[k] = used[k] ? min(p0 + k, in - 1) : p0;
        t.w[k] = w[k];
    }
    return t;
}

template <typename T>
__device__ __forceinline__ float ld(const T* p);
template <>
__device__ __forceinline__ float ld<__half>(const __half* p) { return __half2float(__ldg(p)); }
template <>
__device__ __forceinline__ float ld<float>(const float* p) { return __ldg(p); }

// NT = 2: one resize step (the third tap has weight 0 and repeats the second: not loaded); NT = 3: two steps
template <int NT, typename T>
__device__ __forceinline__ float interp(const T* p, const long long* ro, const Taps& ty, const long long* co,
                                        const Taps& tx) {
    float r[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) {
        const T* q = p + ro[k];
        float v = __fmul_rn(tx.w[0], ld(q + co[0]));
        v = fmaf(tx.w[1], ld(q + co[1]), v);
        r[k] = NT == 3 ? fmaf(tx.w[2], ld(q + co[2]), v) : v;
    }
    float v = __fmul_rn(ty.w[0], r[0]);
    v = fmaf(ty.w[1], r[1], v);
    return NT == 3 ? fmaf(ty.w[2], r[2], v) : v;
}

// The scores and their resize h x w -> M x N, of which the first m x n go on -> H x W (steps == 2), or -> M x N, of which the first
// H x W are the output (steps == 1).
template <typename T>
struct Scores {
    const T* s;
    int B, C, h, w, M, N, m, n, H, W, steps;
    long long sb, sc, sy, sx;
    __device__ __forceinline__ Taps rows(int y) const { return taps(y, h, M, m, H, steps); }
    __device__ __forceinline__ Taps cols(int x) const { return taps(x, w, N, n, W, steps); }
    // class pairs (c even) are adjacent in memory and aligned: one 2-wide load
    __device__ __forceinline__ bool pairs() const {
        return sc == 1 && ((sx | sy | sb) & 1) == 0 && ((uintptr_t)s % (2 * sizeof(T))) == 0;
    }
};

// one output pixel: its taps and the offsets of their rows and columns
struct Pixel {
    Taps ty, tx;
    long long ro[3], co[3];
    template <typename T>
    __device__ __forceinline__ Pixel(const Scores<T>& a, int y, int x) : ty(a.rows(y)), tx(a.cols(x)) {
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            ro[k] = ty.i[k] * a.sy;
            co[k] = tx.i[k] * a.sx;
        }
    }
};

template <int NT, typename T>
__device__ void up_impl(const Scores<T>& a, float* __restrict__ out) {
    const long long plane = (long long)a.H * a.W, n = a.B * plane;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        const long long b = i / plane, px = i % plane;
        const Pixel q(a, int(px / a.W), int(px % a.W));
        const T* p = a.s + b * a.sb;
        float* o = out + b * a.C * plane + px;
        for (int c = 0; c < a.C; ++c) o[c * plane] = interp<NT>(p + c * a.sc, q.ro, q.ty, q.co, q.tx);
    }
}

// `argmax`: the first of the largest, NaN wins
__device__ __forceinline__ bool better(float v, float best) { return !(v <= best) && !isnan(best); }

template <int NT, typename T>
__device__ int argmax_of(const T* p, const Pixel& q, int C, long long sc) {
    float best = -INFINITY;
    int arg = 0;
    for (int c = 0; c < C; ++c) {
        const float v = interp<NT>(p + c * sc, q.ro, q.ty, q.co, q.tx);
        if (better(v, best)) best = v, arg = c;
    }
    return arg;
}

// Labels: one block per TH x TW output tile, classes in chunks of CH. Pass 1: thread (row, j) resizes the tile's source
// row rlo + row along x at output column x0 + j for all CH classes of the chunk (independent loads, half2 pairs of
// classes when they are adjacent in memory) into shared memory; pass 2 along y per pixel: 3 shared loads per class
// instead of 9 global ones, the same fp32 operations in the same order as `interp` (bit-identical labels). A tile whose
// rows span more than RMAX source rows (strong downscaling) takes the per-pixel path. Launch: 256 threads, one block per
// tile (grid-stride over tiles).
constexpr int TW = 32, TH = 8, CH = 16, RMAX = 8, RS = RMAX * TW + 1;  // RMAX = 256 / TW: one pass-1 row per thread row

template <typename T>
__device__ __forceinline__ float2 ld2(const T* p);
template <>
__device__ __forceinline__ float2 ld2<__half>(const __half* p) { return __half22float2(__ldg((const __half2*)p)); }
template <>
__device__ __forceinline__ float2 ld2<float>(const float* p) { return __ldg((const float2*)p); }

template <int NT, typename T>
__device__ void up_argmax_tiled(const Scores<T>& a, long long* __restrict__ out, float* __restrict__ hs) {
    const int tx_ = threadIdx.x % TW, ty_ = threadIdx.x / TW;
    const int nx = (a.W + TW - 1) / TW, ny = (a.H + TH - 1) / TH;
    const long long ntiles = (long long)a.B * nx * ny;
    const bool pairs = a.pairs();
    for (long long tile = blockIdx.x; tile < ntiles; tile += gridDim.x) {
        const int x0 = int(tile % nx) * TW, y0 = int(tile / nx % ny) * TH, x = x0 + tx_, y = y0 + ty_;
        const long long b = tile / nx / ny;
        const int rlo = a.rows(y0).i[0];
        const int rhi = min(a.rows(min(y0 + TH, a.H) - 1).i[0] + 2, a.h - 1);
        const int span = rhi - rlo + 1;
        const Pixel px(a, min(y, a.H - 1), min(x, a.W - 1));
        const Taps &ty = px.ty, &tx = px.tx;
        const T* p = a.s + b * a.sb;
        int arg = 0;
        if (span > RMAX) {  // uniform per block
            arg = argmax_of<NT>(p, px, a.C, a.sc);
        } else {
            float best = -INFINITY;
            const T* q = p + (rlo + min(ty_, span - 1)) * a.sy;  // pass-1 source row of this thread
            for (int c0 = 0; c0 < a.C; c0 += CH) {
                const int cn = min(CH, a.C - c0);
                __syncthreads();  // the previous chunk's (or tile's) pass 2 done
                if (ty_ < span) {
#pragma unroll
                    for (int c = 0; c < CH; c += 2) {  // past the end: the last class again, not read in pass 2
                        float2 v;
                        if (pairs && c + 1 < cn) {
                            const T* qc = q + (c0 + c);
                            const float2 l = ld2(qc + px.co[0]), r = ld2(qc + px.co[1]);
                            v.x = fmaf(tx.w[1], r.x, __fmul_rn(tx.w[0], l.x));
                            v.y = fmaf(tx.w[1], r.y, __fmul_rn(tx.w[0], l.y));
                            if (NT == 3) {
                                const float2 e = ld2(qc + px.co[2]);
                                v.x = fmaf(tx.w[2], e.x, v.x);
                                v.y = fmaf(tx.w[2], e.y, v.y);
                            }
                        } else {
#pragma unroll
                            for (int k = 0; k < 2; ++k) {
                                const T* qc = q + (c0 + min(c + k, cn - 1)) * a.sc;
                                float u = fmaf(tx.w[1], ld(qc + px.co[1]), __fmul_rn(tx.w[0], ld(qc + px.co[0])));
                                if (NT == 3) u = fmaf(tx.w[2], ld(qc + px.co[2]), u);
                                (&v.x)[k] = u;
                            }
                        }
                        hs[c * RS + threadIdx.x] = v.x;
                        hs[(c + 1) * RS + threadIdx.x] = v.y;
                    }
                }
                __syncthreads();
                for (int c = 0; c < cn; ++c) {
                    const float* hc = hs + c * RS + tx_;
                    float v = __fmul_rn(ty.w[0], hc[(ty.i[0] - rlo) * TW]);
                    v = fmaf(ty.w[1], hc[(ty.i[1] - rlo) * TW], v);
                    if (NT == 3) v = fmaf(ty.w[2], hc[(ty.i[2] - rlo) * TW], v);
                    if (better(v, best)) best = v, arg = c0 + c;
                }
            }
        }
        if (x < a.W && y < a.H) out[(b * a.H + y) * a.W + x] = arg;
    }
}

// Labels of fp16 scores with class pairs adjacent in memory, by exact pruning. An output pixel is a convex combination (weights >= 0,
// sum 1) of the NT x NT source pixels from its first taps on, its cell, so a class whose largest score there is below another class's
// smallest cannot be the argmax. `up_prune_h` finds L = max over the classes of their smallest score, then the classes whose largest
// score reaches L - 2e-4 * the largest |score| (far above the rounding of the 9-tap sum), in ascending order: mostly one. cand: int16
// [B * h * w, PK + 1], slot 0 their number, or -1 (all classes) for more than PK or a score that is not finite. One warp per RUN cells
// of a row, lanes over class pairs: each column of a cell also serves its neighbours. `up_argmax_ch`: one thread per output pixel
// compares its cell's candidates with `interp`, so the labels are bit-identical to `up_argmax_h`'s.
constexpr int PK = 31, RUN = 8;

template <int NT>
__device__ void up_prune(const __half* __restrict__ s, short* __restrict__ cand, int B, int C, int h, int w, long long sb,
                         long long sy, long long sx) {
    const int lane = threadIdx.x & 31, runs = (w + RUN - 1) / RUN;
    const long long n = (long long)B * h * runs, warps = (long long)gridDim.x * (blockDim.x >> 5);
    for (long long i = (blockIdx.x * (long long)blockDim.x + threadIdx.x) >> 5; i < n; i += warps) {
        const int y = int(i % h), x0 = int(i / h % runs) * RUN;  // a block's warps below each other: they share rows
        const long long b = i / h / runs;
        const __half* p = s + b * sb;
        short* const o = cand + ((b * h + y) * w + x0) * (PK + 1);
        __half2 sum = __float2half2_rn(0.f), top = sum;  // of all scores: not finite if one is not; the largest |score|
        // f(c, j, lowest, highest) for this lane's class pairs c and the cells x0 + j
        const auto windows = [&](auto f) {
            for (int c = 2 * lane; c < C + 2 * lane; c += 64) {
                const int c1 = min(c, (C - 1) & ~1);  // lanes past the end: the last pair again
                __half2 lo[NT], hi[NT];
#pragma unroll
                for (int k = 0; k < RUN + NT - 1; ++k) {
                    const __half* q = p + min(x0 + k, w - 1) * sx + c1;
#pragma unroll
                    for (int r = 0; r < NT; ++r) {
                        __half2 v = __ldg((const __half2*)(q + min(y + r, h - 1) * sy));
                        if (c1 + 1 == C) v = __halves2half2(__low2half(v), __low2half(v));
                        sum = __hadd2(sum, v);
                        lo[k % NT] = r ? __hmin2(lo[k % NT], v) : v;
                        hi[k % NT] = r ? __hmax2(hi[k % NT], v) : v;
                    }
                    if (k < NT - 1) continue;
                    __half2 a = __hmin2(lo[0], lo[1]), e = __hmax2(hi[0], hi[1]);
                    if (NT == 3) a = __hmin2(a, lo[NT - 1]), e = __hmax2(e, hi[NT - 1]);
                    f(c, k - (NT - 1), a, e);
                }
            }
        };
        float cut[RUN];
        int count[RUN];
#pragma unroll
        for (int j = 0; j < RUN; ++j) cut[j] = -INFINITY, count[j] = 0;
        windows([&](int, int j, __half2 lo, __half2 hi) {
            const float2 v = __half22float2(lo);
            cut[j] = fmaxf(cut[j], fmaxf(v.x, v.y));
            top = __hmax2(top, __hmax2(__habs2(lo), __habs2(hi)));
        });
        const float2 t = __half22float2(top), u = __half22float2(sum);
        float most = fmaxf(t.x, t.y);
#pragma unroll
        for (int d = 16; d; d >>= 1) {
            most = fmaxf(most, __shfl_xor_sync(~0u, most, d));
#pragma unroll
            for (int j = 0; j < RUN; ++j) cut[j] = fmaxf(cut[j], __shfl_xor_sync(~0u, cut[j], d));
        }
        const bool finite = __all_sync(~0u, isfinite(u.x) && isfinite(u.y));
        if (finite)
            windows([&](int c, int j, __half2, __half2 hi) {
                const float2 v = __half22float2(hi);
                const float least = cut[j] - 2e-4f * most;
                const bool even = c < C && v.x >= least, odd = c + 1 < C && v.y >= least;
                const unsigned E = __ballot_sync(~0u, even), O = __ballot_sync(~0u, odd), below = (1u << lane) - 1;
                int at = count[j] + __popc(E & below) + __popc(O & below);
                short* const q = o + j * (PK + 1) + 1;
                if (even && at < PK && x0 + j < w) q[at] = short(c);
                at += even;
                if (odd && at < PK && x0 + j < w) q[at] = short(c + 1);
                count[j] += __popc(E) + __popc(O);
            });
        if (lane < RUN && x0 + lane < w) {
            int mine = 0;
#pragma unroll
            for (int j = 0; j < RUN; ++j)
                if (j == lane) mine = count[j];
            o[lane * (PK + 1)] = short(finite && mine <= PK ? mine : -1);
        }
    }
}

template <int NT>
__device__ void up_argmax_cand(const Scores<__half>& a, long long* __restrict__ out, const short* __restrict__ cand) {
    const unsigned n = (unsigned)a.B * a.H * a.W;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const unsigned row = i / a.W, b = row / a.H;
        const Pixel q(a, int(row % a.H), int(i % a.W));
        const __half* p = a.s + b * a.sb;
        const short* o = cand + (((long long)b * a.h + q.ty.i[0]) * a.w + q.tx.i[0]) * (PK + 1);
        const int count = o[0];
        int arg = o[1];
        if (count < 0) {
            arg = argmax_of<NT>(p, q, a.C, 1);
        } else if (count > 1) {
            float best = -INFINITY;
            for (int k = 1; k <= count; ++k) {
                const float v = interp<NT>(p + o[k], q.ro, q.ty, q.co, q.tx);
                if (better(v, best)) best = v, arg = o[k];
            }
        }
        out[i] = arg;
    }
}

#define UP_ARGS(T) const T *__restrict__ s, void *__restrict__ out, int B, int C, int h, int w, int M, int N, int m, int n, \
                   int H, int W, int steps, long long sb, long long sc, long long sy, long long sx
#define UP(T, F, OUT, ...)                                                                                                   \
    const Scores<T> a{s, B, C, h, w, M, N, m, n, H, W, steps, sb, sc, sy, sx};                                               \
    if (steps == 1) F<2>(a, (OUT*)out, ##__VA_ARGS__);                                                                       \
    else F<3>(a, (OUT*)out, ##__VA_ARGS__);
extern "C" __global__ void up_h(UP_ARGS(__half)) { UP(__half, up_impl, float) }
extern "C" __global__ void up_f(UP_ARGS(float)) { UP(float, up_impl, float) }
extern "C" __global__ void __launch_bounds__(256) up_argmax_h(UP_ARGS(__half)) {
    __shared__ float hs[CH * RS];
    UP(__half, up_argmax_tiled, long long, hs)
}
extern "C" __global__ void __launch_bounds__(256) up_argmax_f(UP_ARGS(float)) {
    __shared__ float hs[CH * RS];
    UP(float, up_argmax_tiled, long long, hs)
}
extern "C" __global__ void up_argmax_ch(UP_ARGS(__half), const short* __restrict__ cand) {
    UP(__half, up_argmax_cand, long long, cand)
}
extern "C" __global__ void up_prune_h(const __half* __restrict__ s, short* __restrict__ cand, int B, int C, int h, int w, int steps,
                                      long long sb, long long sy, long long sx) {
    if (steps == 1) up_prune<2>(s, cand, B, C, h, w, sb, sy, sx);
    else up_prune<3>(s, cand, B, C, h, w, sb, sy, sx);
}

// HRNet / SegFormer fuse term: out = relu?(base + half(resize(z))), all fp16 dense NHWC [B, H, W, C] (z: [B, h, w, C]),
// z resized through one or two steps as above (h x w -> M x N -> H x W). The resized value is rounded to fp16 before
// the add, as PyTorch's fp16 resize + add. One thread per V channels (`up_add_h`: V = 2, C even; `up_add8_h`: V = 8,
// C % 8 == 0 and 16-byte aligned tensors); one step reads 2 x 2 taps, two steps 3 x 3. out may alias base.
template <int V>
struct Vec {
    __half2 h[V / 2];
};

template <int NT, int V>
__device__ void up_add_impl(const __half* __restrict__ z, const __half* base, __half* out, int B, int C, int h, int w,
                            int M, int N, int H, int W, int steps, int relu) {
    using VT = Vec<V>;
    int cvn = C / V;
    long long n = (long long)B * H * W * cvn;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        int cv = (int)(i % cvn);
        long long p = i / cvn;
        int x = (int)(p % W);
        long long t = p / W;
        int y = (int)(t % H);
        int b = (int)(t / H);
        Taps ty = taps(y, h, M, M, H, steps), tx = taps(x, w, N, N, W, steps);
        const VT* zb = (const VT*)z + (long long)b * h * w * cvn + cv;
        float r[NT][V];
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            const VT* q = zb + (long long)ty.i[k] * w * cvn;
            VT a[NT];
#pragma unroll
            for (int l = 0; l < NT; ++l) a[l] = q[(long long)tx.i[l] * cvn];
#pragma unroll
            for (int e = 0; e < V / 2; ++e) {
                float2 f0 = __half22float2(a[0].h[e]), f1 = __half22float2(a[1].h[e]);
                float vx = fmaf(tx.w[1], f1.x, __fmul_rn(tx.w[0], f0.x));
                float vy = fmaf(tx.w[1], f1.y, __fmul_rn(tx.w[0], f0.y));
                if (NT == 3) {
                    float2 f2 = __half22float2(a[NT - 1].h[e]);
                    vx = fmaf(tx.w[2], f2.x, vx);
                    vy = fmaf(tx.w[2], f2.y, vy);
                }
                r[k][2 * e] = vx;
                r[k][2 * e + 1] = vy;
            }
        }
        VT sb = ((const VT*)base)[i], o;
#pragma unroll
        for (int e = 0; e < V / 2; ++e) {
            float u[2];
#pragma unroll
            for (int d = 0; d < 2; ++d) {
                float v = fmaf(ty.w[1], r[1][2 * e + d], __fmul_rn(ty.w[0], r[0][2 * e + d]));
                u[d] = NT == 3 ? fmaf(ty.w[2], r[NT - 1][2 * e + d], v) : v;
            }
            float2 uh = __half22float2(__floats2half2_rn(u[0], u[1]));
            float2 s = __half22float2(sb.h[e]);
            float ox = __half2float(__float2half_rn(s.x + uh.x)), oy = __half2float(__float2half_rn(s.y + uh.y));
            if (relu) {
                ox = fmaxf(ox, 0.f);
                oy = fmaxf(oy, 0.f);
            }
            o.h[e] = __floats2half2_rn(ox, oy);
        }
        ((VT*)out)[i] = o;
    }
}

#define ADD_ARGS const __half *__restrict__ z, const __half *base, __half *out, int B, int C, int h, int w, int M, \
                 int N, int H, int W, int steps, int relu
#define ADD_DISPATCH(V) \
    if (steps == 1) up_add_impl<2, V>(z, base, out, B, C, h, w, M, N, H, W, steps, relu); \
    else up_add_impl<3, V>(z, base, out, B, C, h, w, M, N, H, W, steps, relu);

extern "C" __global__ void up_add_h(ADD_ARGS) { ADD_DISPATCH(2) }
extern "C" __global__ void up_add8_h(ADD_ARGS) { ADD_DISPATCH(8) }
