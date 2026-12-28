// `mask_up.cu` for AMD GPUs: the scores of `mask_cls` on the matrix instructions of RDNA 3 (`../hip/wmma.h`).
#include "mask_up.cu"
#include "wmma.h"

// `mc_impl`, whose passes this repeats, but a wave multiplies its tile row of 16 pixels at once, and a thread has every other
// class of one pixel: 16 mt + 2 e + upper(), the opposite lane the rest. The activated masks stay in registers.
// a: probs^T [KC, MT * 16, 16].
template <int MT>
DEVICE void mc_amd(const __half* m, const __half* a, void* out,
                                        int Q, int NC, int Hm, int Wm, int hp, int wp, int rh, int rw, int H, int W,
                                        int maxr, int maxc, int maxh, int maxw, int scores) {
    constexpr int NT = CTY * 32;
    extern __shared__ __align__(16) unsigned char sm[];
    float* hbuf = reinterpret_cast<float*>(sm);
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

    // output stage: the thread's pixel, queries up * 8 .. + 8 of the chunk
    const int up = upper() ? 1 : 0, p = warp * CTX + (lane & 15);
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
            cp4(raw + k, m + (ok ? q * plane + rt[w.kk] : 0), ok);
        }
        cp_commit();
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
    Float8 acc[MT];
#pragma unroll
    for (int i = 0; i < MT; ++i) acc[i] = Float8{};
    auto outputs = [&](int qc) {  // queries past Q: zero masks, finite outputs (their probs are zero)
        Half8 own;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float* v = vbuf + (up * 8 + e) * RC + off;
            own[e] = (_Float16)sigf(round_h(lerp2(ty.l0, ty.l1, lerp2(tx.l0, tx.l1, v[0], v[1]), lerp2(tx.l0, tx.l1, v[C], v[C + 1]))));
        }
        const Half16 pixel = both(own);
        const Global of = (Global)a + ((int64_t)qc * MT * 16 + (lane & 15)) * 16;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) acc[mt] = multiply(*(GLOBAL Aligned16*)(of + mt * 256), pixel, acc[mt]);
    };

    prefetch(0);
    cp_wait_all();
    __syncthreads();
    xpass();
    __syncthreads();
    for (int qc = 0; qc < KC; ++qc) {
        if (qc + 1 < KC) prefetch(qc + 1);  // raw is free: xpass(qc) is behind the last barrier
        ypass();
        cp_wait_all();
        __syncthreads();
        outputs(qc);
        if (qc + 1 < KC) xpass();
        __syncthreads();
    }

    const int y = y0 + warp, x = x0 + (lane & 15);
    if (scores) {
#pragma unroll
        for (int i = 0; i < MT * 8; ++i) {
            const int c = 2 * i + up;
            if (c < NC && y < H && x < W) static_cast<__half*>(out)[((int64_t)c * H + y) * W + x] = __float2half_rn(acc[i / 8][i % 8]);
        }
        return;
    }
    float best = 0.f;
    int bi = 1 << 30;
#pragma unroll
    for (int i = 0; i < MT * 8; ++i) {
        const int c = 2 * i + up;
        const float v = round_h(acc[i / 8][i % 8]);
        if (c < NC && (bi == 1 << 30 || beats(v, best))) best = v, bi = c;
    }
    const float ov = opposite(best);
    const int oi = (int)opposite((unsigned)bi);
    const bool same = ov == best || (ov != ov && best != best);
    if (oi != 1 << 30 && (bi == 1 << 30 || beats(ov, best) || (same && oi < bi))) bi = oi;
    if (!up && y < H && x < W) static_cast<long long*>(out)[(int64_t)y * W + x] = bi;
}

#define AMD(mt)                                                                                                                      \
    extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(CTY * 32, CTY * 32))) void mask_cls##mt##_amd(                  \
        const __half* m, const __half* a, void* out, int Q, int NC, int Hm, int Wm, int hp, int wp, int rh, int rw, int H, int W,    \
        int maxr, int maxc, int maxh, int maxw, int scores) {                                                                        \
        mc_amd<mt>(m, a, out, Q, NC, Hm, Wm, hp, wp, rh, rw, H, W, maxr, maxc, maxh, maxw, scores);                                  \
    }
AMD(2)
AMD(4)
AMD(6)
AMD(8)
AMD(10)
