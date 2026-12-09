// mask_up: fp16 sigmoid(resize(crop(resize(masks)))) of MaskFormer-style mask logits, written straight into row
// strips (OneFormer semantic post-processing). Both resizes are PyTorch `upsample_bilinear2d` (align_corners=False)
// with the same fp32 operations and fp16 rounding after each step, and the sigmoid equals PyTorch's fp16 sigmoid for
// every fp16 input (checked exhaustively): the strips equal the torch path bit for bit (finite masks).
//
// Block: an output tile of TY rows x TX columns, a run of queries. Per query, the first-step values the tile reads (a
// region of the intermediate grid, fp32 in shared memory) are formed separably: x-interpolated mask rows, then the
// y-interpolation, the same operations as one bilinear step. Each thread then forms VX consecutive outputs of a row.
// Three-stage pipeline, one barrier per query: outputs of q, y-pass of q + 1, x-pass of q + 2 (its loads first).
#include <cuda_fp16.h>
#include <stdint.h>

namespace {

constexpr int TY = 16, VX = 8;
constexpr int KV = 4, KH = 2;  // region / x-pass values per thread kept in registers (more: a plain loop)

struct Tap {
    int i0, i1;
    float l0, l1;
};

// Source taps of output index o for in -> out (PyTorch area_pixel_compute_source_index + upsample_bilinear2d).
__device__ __forceinline__ Tap tap(int o, int in, int out) {
    const float scale = static_cast<float>(in) / out;
    float src = fmaf(scale, o + 0.5f, -0.5f);  // contracted, as PyTorch's build
    src = src < 0.f ? 0.f : src;
    Tap t;
    t.i0 = static_cast<int>(src);
    t.i1 = t.i0 + (t.i0 < in - 1 ? 1 : 0);
    t.l1 = src - t.i0;
    t.l0 = 1.f - t.l1;
    return t;
}

// One bilinear tap pair in PyTorch's order (checked bit for bit): first product rounded, second fused.
__device__ __forceinline__ float lerp2(float l0, float l1, float a, float b) { return fmaf(l0, a, __fmul_rn(l1, b)); }

__device__ __forceinline__ float ldh(const __half* p) { return __half2float(__ldg(p)); }

__device__ __forceinline__ float round_h(float x) { return __half2float(__float2half_rn(x)); }

// fp16 sigmoid: equals PyTorch's (`1 / (1 + exp(-s))` in fp32, rounded) for every fp16 s (exhaustive: `sig_test`).
__device__ __forceinline__ float sigf(float s) {  // before the rounding to fp16
    s = s < -80.f ? -80.f : s;  // keeps NaN; 1 + exp(80) stays in the normal range of the reciprocal
    const float d = 1.f + __expf(-s);
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(d));
    return fmaf(y, fmaf(-d, y, 1.f), y);  // one Newton step
}
__device__ __forceinline__ __half sigm(float s) { return __float2half_rn(sigf(s)); }

struct VT {
    int h0, h1;
    float l0, l1;
};
struct HT {
    int o, dx;
    float l0, l1;
};

}  // namespace

// The sigmoid alone (tests: all fp16 values against torch.sigmoid).
extern "C" __global__ void sig_test(const __half* __restrict__ in, __half* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = sigm(__half2float(in[i]));
}

// m: [Q, Hm, Wm] fp16 (one image); out: [Q, rows, W] fp16, the output rows row0 .. row0 + rows - 1.
// Steps: (Hm, Wm) -> (hp, wp), crop to (rh, rw), -> (H, W). Grid (ceil(W / TX), ceil(rows / TY), ceil(Q / qper)).
// The region has one extra row / column (the clamped neighbour), so an output's taps are always (i, i + 1).
// Dynamic shared memory: 2 maxh * maxc floats (x-pass), (maxr + maxc) Taps, 2 maxr * maxc floats (region);
// maxr, maxc, maxh: bounds from the host.
template <int TX>
__device__ __forceinline__ void mu_impl(const __half* __restrict__ m, __half* __restrict__ out, int Q, int Hm, int Wm,
                                        int hp, int wp, int rh, int rw, int H, int W, int row0, int rows, int qper,
                                        int maxr, int maxc, int maxh) {
    constexpr int LANES = TX / VX, THREADS = LANES * TY;
    extern __shared__ __align__(16) unsigned char sm[];
    float* hbuf = reinterpret_cast<float*>(sm);
    Tap* sy = reinterpret_cast<Tap*>(hbuf + 2 * maxh * maxc);
    Tap* sx = sy + maxr;
    float* vbuf = reinterpret_cast<float*>(sx + maxc);
    const int vsize = maxr * maxc, hsize = maxh * maxc;

    const int tid = threadIdx.x, tr = tid / LANES, tc = tid % LANES;
    const int x0 = blockIdx.x * TX, y0 = row0 + blockIdx.y * TY;
    const int ylast = min(y0 + TY, row0 + rows) - 1, xlast = min(x0 + TX, W) - 1;
    const int ilo = tap(y0, rh, H).i0, jlo = tap(x0, rw, W).i0;
    const int R = tap(ylast, rh, H).i0 - ilo + 2, C = tap(xlast, rw, W).i0 - jlo + 2, RC = R * C;
    const int mlo = tap(ilo, Hm, hp).i0, MH = tap(min(ilo + R - 1, rh - 1), Hm, hp).i1 - mlo + 1, MC = MH * C;
    for (int k = tid; k < R; k += THREADS) {
        Tap t = tap(min(ilo + k, rh - 1), Hm, hp);
        t.i0 = (t.i0 - mlo) * C;
        t.i1 = (t.i1 - mlo) * C;
        sy[k] = t;
    }
    for (int k = tid; k < C; k += THREADS) sx[k] = tap(min(jlo + k, rw - 1), Wm, wp);

    const int y = y0 + tr, xs = x0 + tc * VX;
    const bool live = y <= ylast && xs < W;
    const Tap ty = tap(min(y, ylast), rh, H);
    int off[VX];
    float xl0[VX], xl1[VX];
#pragma unroll
    for (int e = 0; e < VX; ++e) {
        const Tap t = tap(min(xs + e, xlast), rw, W);
        off[e] = (ty.i0 - ilo) * C + t.i0 - jlo;
        xl0[e] = t.l0;
        xl1[e] = t.l1;
    }
    const bool vec = (W % VX) == 0 && (reinterpret_cast<uintptr_t>(out) & 15) == 0;
    __syncthreads();
    auto vt_of = [&](int k) {
        const int r = k / C, c = k - r * C;
        const Tap a = sy[r];
        return VT{a.i0 + c, a.i1 + c, a.l0, a.l1};
    };
    auto ht_of = [&](int k) {
        const int r = k / C;
        const Tap b = sx[k - r * C];
        return HT{(mlo + r) * Wm + b.i0, b.i1 - b.i0, b.l0, b.l1};
    };
    VT vt[KV];
    HT ht[KH];
#pragma unroll
    for (int j = 0; j < KV; ++j)
        if (tid + j * THREADS < RC) vt[j] = vt_of(tid + j * THREADS);
#pragma unroll
    for (int j = 0; j < KH; ++j)
        if (tid + j * THREADS < MC) ht[j] = ht_of(tid + j * THREADS);

    const int q0 = blockIdx.z * qper, qend = min(Q, q0 + qper);
    const long long plane = static_cast<long long>(Hm) * Wm;
    auto xpass = [&](const __half* mq, float* hb, int kfrom) {
        for (int k = kfrom; k < MC; k += THREADS) {
            const HT d = ht_of(k);
            hb[k] = lerp2(d.l0, d.l1, ldh(mq + d.o), ldh(mq + d.o + d.dx));
        }
    };
    auto ypass = [&](const float* hb, float* vb) {
#pragma unroll
        for (int j = 0; j < KV; ++j) {
            const VT& d = vt[j];
            if (tid + j * THREADS < RC) vb[tid + j * THREADS] = round_h(lerp2(d.l0, d.l1, hb[d.h0], hb[d.h1]));
        }
        for (int k = tid + KV * THREADS; k < RC; k += THREADS) {
            const VT d = vt_of(k);
            vb[k] = round_h(lerp2(d.l0, d.l1, hb[d.h0], hb[d.h1]));
        }
    };
    xpass(m + q0 * plane, hbuf, tid);
    __syncthreads();
    ypass(hbuf, vbuf);
    if (q0 + 1 < qend) xpass(m + (q0 + 1) * plane, hbuf + hsize, tid);
    __syncthreads();
    for (int q = q0; q < qend; ++q) {
        const int t = q - q0;
        const float* v = vbuf + (t & 1) * vsize;
        float* vn = vbuf + ((t + 1) & 1) * vsize;
        const float* hn = hbuf + ((t + 1) & 1) * hsize;
        float* hnn = hbuf + (t & 1) * hsize;
        const bool n2 = q + 2 < qend;
        const __half* mq2 = m + (q + 2) * plane;
        float lv[KH][2];
#pragma unroll
        for (int j = 0; j < KH; ++j)
            if (n2 && tid + j * THREADS < MC) {
                lv[j][0] = ldh(mq2 + ht[j].o);
                lv[j][1] = ldh(mq2 + ht[j].o + ht[j].dx);
            }
        if (live) {
            __align__(16) __half o[VX];
#pragma unroll
            for (int e = 0; e < VX; ++e) {
                const float* a = v + off[e];
                const float s = round_h(lerp2(ty.l0, ty.l1, lerp2(xl0[e], xl1[e], a[0], a[1]),
                                              lerp2(xl0[e], xl1[e], a[C], a[C + 1])));
                o[e] = sigm(s);
            }
            __half* dst = out + (static_cast<long long>(q) * rows + (y - row0)) * W + xs;
            if (vec && xs + VX <= W) {
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(o);
            } else {
#pragma unroll
                for (int e = 0; e < VX; ++e)
                    if (xs + e < W) dst[e] = o[e];
            }
        }
        if (q + 1 < qend) ypass(hn, vn);
        if (n2) {
#pragma unroll
            for (int j = 0; j < KH; ++j)
                if (tid + j * THREADS < MC) hnn[tid + j * THREADS] = lerp2(ht[j].l0, ht[j].l1, lv[j][0], lv[j][1]);
            xpass(mq2, hnn, tid + KH * THREADS);
        }
        __syncthreads();
    }
}

#define MU(name, tx, minb)                                                                                          \
    extern "C" __global__ void __launch_bounds__(tx / VX * TY, minb)                                                 \
        name(const __half* __restrict__ m, __half* __restrict__ out, int Q, int Hm, int Wm, int hp, int wp, int rh, \
             int rw, int H, int W, int row0, int rows, int qper, int maxr, int maxc, int maxh) {                    \
        mu_impl<tx>(m, out, Q, Hm, Wm, hp, wp, rh, rw, H, W, row0, rows, qper, maxr, maxc, maxh);                    \
    }
// 128-column tiles; 64 where the region of a 128-column tile exceeds 48 KB (downscaled outputs). 768 threads per SM.
MU(mask_up128, 128, 3)
MU(mask_up64, 64, 6)

// mask_cls: the semantic scores `sum_q probs[q, c] * sigmoid(mask_q)` at image size without the activated masks or the
// scores in memory: per 8 x 16 output tile, chunks of 16 queries are activated exactly as `mask_up` (fp16 in shared
// memory) and multiplied on the tensor cores (mma m16n8k16, fp32 accumulators for all MT * 16 classes); the epilogue
// writes the fp16 scores [C, H, W] (scores = 1) or their argmax (first maximum, NaN largest, as torch) as int64 [H, W]. Both outputs
// come from the same fp16-rounded accumulators, so the labels are exactly the argmax of the scores.
// a: probs^T [MT * 16, KC * 16] (zero-padded) in fragment order [KC][MT][32 lanes] uint4 (`mask_up.classify`).
// Warp w owns tile row w (16 pixels = 2 n-tiles). Per chunk: y-pass + mma of the previous chunk | barrier | outputs into
// S + x-pass of the next chunk | barrier; the masks region of the next chunk is copied asynchronously meanwhile
// (`raw`). The x- / y-pass items of a chunk ([16 queries][region]) use per-block tap tables and incremental indices
// (no divisions). fp16 conversions in the output stage go two at a time (they bound it). Dynamic shared memory: S,
// KQ (maxh + maxr) maxc floats, the tables, raw (KQ maxh maxw words).
namespace {
// tile rows (one per warp) and columns, queries per chunk, S row stride in halves (no bank conflicts)
constexpr int CTY = 8, CTX = 16, KQ = 16, SST = KQ + 8;

__device__ __forceinline__ void mma16816(float* d, const uint4& a, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// a "beats" b for torch's argmax: larger, NaN above everything (ties: the caller keeps the lower class)
__device__ __forceinline__ bool beats(float a, float b) { return a > b || (a != a && b == b); }

// 4-byte asynchronous copy global -> shared (zero fill when bytes == 0)
__device__ __forceinline__ void cp_async4(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))),
                 "l"(src), "r"(bytes));
}

// Walks items k = tid, tid + NT, .. of a [KQ][n] grid as (query, position) without divisions.
struct Walk {
    int qi, kk, dq, dk;
    __device__ __forceinline__ Walk(int tid, int n, int nt) : qi(tid / n), kk(tid % n), dq(nt / n), dk(nt % n) {}
    __device__ __forceinline__ void next(int n) {
        qi += dq;
        kk += dk;
        if (kk >= n) {
            kk -= n;
            ++qi;
        }
    }
};
}  // namespace

template <int MT>
__device__ __forceinline__ void mc_impl(const __half* __restrict__ m, const uint4* __restrict__ a, void* __restrict__ out,
                                        int Q, int NC, int Hm, int Wm, int hp, int wp, int rh, int rw, int H, int W,
                                        int maxr, int maxc, int maxh, int maxw, int scores) {
    constexpr int NT = CTY * 32, P = CTY * CTX;
    extern __shared__ __align__(16) unsigned char sm[];
    __half* S = reinterpret_cast<__half*>(sm);
    float* hbuf = reinterpret_cast<float*>(S + P * SST);
    float* vbuf = hbuf + KQ * maxh * maxc;
    VT* yt = reinterpret_cast<VT*>(vbuf + KQ * maxr * maxc);  // per region position: x-pass offsets + weights
    HT* xt = reinterpret_cast<HT*>(yt + maxr * maxc);         // per x-pass position: raw offset, step, weights
    int* rt = reinterpret_cast<int*>(xt + maxh * maxc);        // per raw word: mask offset
    uint32_t* raw = reinterpret_cast<uint32_t*>(rt + maxh * maxw);  // the masks region of a chunk, [KQ][MH][NW] words

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int x0 = blockIdx.x * CTX, y0 = blockIdx.y * CTY;
    const int ylast = min(y0 + CTY, H) - 1, xlast = min(x0 + CTX, W) - 1;
    const int ilo = tap(y0, rh, H).i0, jlo = tap(x0, rw, W).i0;
    const int R = tap(ylast, rh, H).i0 - ilo + 2, C = tap(xlast, rw, W).i0 - jlo + 2, RC = R * C;
    const int mlo = tap(ilo, Hm, hp).i0, MH = tap(min(ilo + R - 1, rh - 1), Hm, hp).i1 - mlo + 1, MC = MH * C;
    const int ce = tap(jlo, Wm, wp).i0 & ~1, NW = (tap(min(jlo + C - 1, rw - 1), Wm, wp).i1 - ce) / 2 + 1, RW = MH * NW;
    for (int k = tid; k < RC; k += NT) {
        const int r = k / C, c = k - r * C;
        const Tap t = tap(min(ilo + r, rh - 1), Hm, hp);
        yt[k] = VT{(t.i0 - mlo) * C + c, (t.i1 - mlo) * C + c, t.l0, t.l1};
    }
    for (int k = tid; k < MC; k += NT) {
        const int r = k / C, c = k - r * C;
        const Tap t = tap(min(jlo + c, rw - 1), Wm, wp);
        xt[k] = HT{r * 2 * NW + t.i0 - ce, t.i1 - t.i0, t.l0, t.l1};
    }
    for (int k = tid; k < RW; k += NT) {
        const int r = k / NW;
        rt[k] = (mlo + r) * Wm + ce + 2 * (k - r * NW);
    }

    // output stage: pixel p of the tile, queries qh * QT .. + QT of the chunk
    constexpr int QT = KQ * P / NT;
    const int p = tid % P, qh = tid / P;
    const Tap ty = tap(min(y0 + p / CTX, ylast), rh, H), tx = tap(min(x0 + p % CTX, xlast), rw, W);
    const int off = (ty.i0 - ilo) * C + tx.i0 - jlo;
    const long long plane = static_cast<long long>(Hm) * Wm;
    const int KC = (Q + KQ - 1) / KQ, nx = KQ * MC, ny = KQ * RC;
    const Walk wx0(tid, MC, NT), wy0(tid, RC, NT), wr0(tid, RW, NT);
    __syncthreads();

    auto prefetch = [&](int qc) {  // the chunk's masks region (zeros past Q) -> raw, asynchronous
        Walk w = wr0;
        for (int k = tid; k < KQ * RW; k += NT, w.next(RW)) {
            const int q = qc * KQ + w.qi;
            const bool ok = q < Q;
            cp_async4(raw + k, m + (ok ? q * plane + rt[w.kk] : 0), ok ? 4 : 0);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    auto xpass = [&]() {
        Walk w = wx0;
        const __half* rh_ = reinterpret_cast<const __half*>(raw);
        for (int k = tid; k < nx; k += NT, w.next(MC)) {
            const HT d = xt[w.kk];
            const __half* mq = rh_ + w.qi * 2 * RW + d.o;
            hbuf[k] = lerp2(d.l0, d.l1, __half2float(mq[0]), __half2float(mq[d.dx]));
        }
    };
    auto ypass = [&]() {
        Walk w = wy0;
        for (int k = tid; k < ny; k += NT, w.next(RC)) {
            const VT d = yt[w.kk];
            const float* hb = hbuf + w.qi * MC;
            vbuf[k] = round_h(lerp2(d.l0, d.l1, hb[d.h0], hb[d.h1]));
        }
    };
    auto outputs = [&](int qc) {
        // queries past Q: zero masks, finite outputs (their probs are zero); conversions two at a time
        __align__(16) __half2 o[QT / 2];
#pragma unroll
        for (int e = 0; e < QT; e += 2) {
            float s[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float* v = vbuf + (qh * QT + e + j) * RC + off;
                s[j] = lerp2(ty.l0, ty.l1, lerp2(tx.l0, tx.l1, v[0], v[1]), lerp2(tx.l0, tx.l1, v[C], v[C + 1]));
            }
            const float2 r = __half22float2(__floats2half2_rn(s[0], s[1]));
            o[e / 2] = __floats2half2_rn(sigf(r.x), sigf(r.y));
        }
#pragma unroll
        for (int e = 0; e < QT / 8; ++e)
            reinterpret_cast<uint4*>(S + p * SST + qh * QT)[e] = reinterpret_cast<const uint4*>(o)[e];
    };
    float acc[MT][2][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;
    auto mma = [&](int qc) {
#pragma unroll
        for (int ks = 0; ks < KQ / 16; ++ks) {
            uint32_t b[2][2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const __half* s = S + (warp * CTX + nt * 8 + (lane >> 2)) * SST + ks * 16 + 2 * (lane & 3);
                b[nt][0] = *reinterpret_cast<const uint32_t*>(s);
                b[nt][1] = *reinterpret_cast<const uint32_t*>(s + 8);
            }
            const uint4* af = a + (static_cast<long long>(qc) * (KQ / 16) + ks) * MT * 32 + lane;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const uint4 f = __ldg(af + mt * 32);
                mma16816(acc[mt][0], f, b[0][0], b[0][1]);
                mma16816(acc[mt][1], f, b[1][0], b[1][1]);
            }
        }
    };

    prefetch(0);
    asm volatile("cp.async.wait_all;\n" ::);
    __syncthreads();
    xpass();
    __syncthreads();
    for (int qc = 0; qc < KC; ++qc) {
        if (qc + 1 < KC) prefetch(qc + 1);  // raw is free: xpass(qc) is behind the last barrier
        ypass();
        if (qc > 0) mma(qc - 1);
        asm volatile("cp.async.wait_all;\n" ::);
        __syncthreads();
        outputs(qc);
        if (qc + 1 < KC) xpass();
        __syncthreads();
    }
    mma(KC - 1);

    const int y = y0 + warp, g = lane >> 2;
    if (y >= H) return;
    if (scores) {
        __half* o = static_cast<__half*>(out);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int c = mt * 16 + g + 8 * h;
                if (c >= NC) continue;
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int x = x0 + nt * 8 + 2 * (lane & 3);
                    const long long i = (static_cast<long long>(c) * H + y) * W + x;
                    const float v0 = acc[mt][nt][2 * h], v1 = acc[mt][nt][2 * h + 1];
                    if (x + 1 < W && (i & 1) == 0) {
                        *reinterpret_cast<__half2*>(o + i) = __floats2half2_rn(v0, v1);
                    } else {
                        if (x < W) o[i] = __float2half_rn(v0);
                        if (x + 1 < W) o[i + 1] = __float2half_rn(v1);
                    }
                }
            }
        return;
    }
    long long* lab = static_cast<long long*>(out);
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float best = 0.f;
            int bi = 1 << 30;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int c = mt * 16 + g + 8 * h;
                    const float v = round_h(acc[mt][nt][2 * h + j]);
                    if (c < NC && (bi == 1 << 30 || beats(v, best))) {
                        best = v;
                        bi = c;
                    }
                }
#pragma unroll
            for (int s = 4; s < 32; s <<= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, best, s);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, s);
                const bool same = ov == best || (ov != ov && best != best);
                if (oi != 1 << 30 && (bi == 1 << 30 || beats(ov, best) || (same && oi < bi))) {
                    best = ov;
                    bi = oi;
                }
            }
            const int x = x0 + nt * 8 + 2 * (lane & 3) + j;
            if (g == 0 && x < W) lab[static_cast<long long>(y) * W + x] = bi;
        }
}

#define MC(mt)                                                                                                       \
    extern "C" __global__ void __launch_bounds__(CTY * 32, 2)                                                       \
        mask_cls##mt(const __half* __restrict__ m, const uint4* __restrict__ a, void* __restrict__ out, int Q, int NC, \
                     int Hm, int Wm, int hp, int wp, int rh, int rw, int H, int W, int maxr, int maxc, int maxh,      \
                     int maxw, int scores) {                                                                         \
        mc_impl<mt>(m, a, out, Q, NC, Hm, Wm, hp, wp, rh, rw, H, W, maxr, maxc, maxh, maxw, scores);                 \
    }
// up to 32 / 64 / 96 / 128 / 160 classes
MC(2)
MC(4)
MC(6)
MC(8)
MC(10)
