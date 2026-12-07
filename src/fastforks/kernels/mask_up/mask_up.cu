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
__device__ __forceinline__ __half sigm(float s) {
    s = s < -80.f ? -80.f : s;  // keeps NaN; 1 + exp(80) stays in the normal range of the reciprocal
    const float d = 1.f + __expf(-s);
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(d));
    return __float2half_rn(fmaf(y, fmaf(-d, y, 1.f), y));  // one Newton step
}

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
