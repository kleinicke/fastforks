// 3 x 3 stride-1 (padding 1) convolutions with few channels (C, K = 32 .. 64) on halo tiles, NHWC fp16, fp16
// accumulation on mma.sync m16n8k16. The implicit-GEMM convs (fvm_conv's CUTLASS conv_fused, fvm_r3's gconv2) re-read
// the input once per tap and keep 64 .. 128 output channels per tile: on HRNet's 32-channel branch that is half the
// MMA width wasted and ~2x the memory bound. Here a persistent CTA keeps all weights in shared memory, stages one
// 16 x 24 output tile plus its 1-pixel halo once (cp.async; the next tile loads while the epilogue runs) and runs all
// 9 taps from it.
//
// Same bits as the conv it replaces (the MMA chain of every output is the same instruction sequence):
//   ORD 0: fvm_conv conv_fused (CUTLASS fprop, optimized iterator): 32-channel blocks outermost, then taps r, s, then
//          the two k16 halves; epilogue act(float(acc) + bias + res) rounded once.
//   ORD 1: fvm_r3 gconv2: taps outermost, then 16-channel blocks; epilogue __hadd2(acc, bias), ReLU on half2.
//   (C <= 32: both orders are the same.)
//
//   y = act(conv(x, w) + bias[k] (+ res[n, p, q, k]))   x [N, H, W, ldx] (channel slice of a wider map allowed),
//   w [K, 3, 3, C], res [N, H, W, K] packed, y [N, H, W, ldy]; bias fp16, or fp32 with fb = 1 (ORD 0 only: then the
//   epilogue is cutlass_conv's mode-2 affine, float(acc) + bias (+ res), rounded once)
//
// NRM instances first replace every in-image input value of channel c by group_silu's normalize_silu8 with unit
// weight and zero bias, half(v / (1 + expf(-v))) for v = (x - mean[n, c]) * rstd[n, c] (stats float2 [N * C]); the
// zero padding stays zero. That is InstanceNorm + SiLU applied to x before the conv, without writing it out.
#include <cuda_fp16.h>

__device__ __forceinline__ float act_cutlass(float v, int act) {  // fvm_conv act_f
    switch (act) {
        case 1: return fmaxf(v, 0.f);
        case 2: return fminf(fmaxf(v, 0.f), 6.f);
        case 3: return v / (1.f + __expf(-v));
        case 4: return v * fminf(fmaxf(v + 3.f, 0.f), 6.f) * (1.f / 6.f);
        case 5: return 0.5f * v * (1.f + erff(v * 0.70710678118654752f));
        case 6: return 0.5f * v * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    }
    return v;
}
__device__ __forceinline__ float act_r3(float v, int act) {  // fvm_r3 actf (gconv2)
    switch (act) {
        case 1: return fmaxf(v, 0.f);
        case 2: return fminf(fmaxf(v, 0.f), 6.f);
        case 3: return __fdividef(v, 1.f + __expf(-v));
        case 4: return v * fminf(fmaxf(v + 3.f, 0.f), 6.f) * (1.f / 6.f);
    }
    return v;
}

__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(void* dst, const void* src, bool pred) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(pred ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void ldsm4(unsigned* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma16816(unsigned* d, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ __half2 u2h(unsigned u) { return *reinterpret_cast<__half2*>(&u); }
// The fast path of nvcc's IEEE n / d (sm_80 .. sm_120: MUFU.RCP, one Newton step, a correction FMA), without its
// FCHK branch to the slow path: correctly rounded for normal n, d whose quotient and intermediates stay normal (the
// caller checks a safe range and falls back to n / d), so the 8 divisions of a pack interleave instead of running
// one after the other between branches.
__device__ __forceinline__ float div_fast(float n, float d) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    r = __fmaf_rn(r, __fmaf_rn(-d, r, 1.f), r);
    float q = __fmaf_rn(n, r, 0.f);
    return __fmaf_rn(r, __fmaf_rn(-d, q, n), q);
}


// Shared memory: weights [C / 16][9][K][16] then the halo tile [C / 16][NPIX][16]; 32-byte rows, the two 16-byte
// halves swapped every 4 rows (8 consecutive rows of an ldmatrix hit 8 different bank groups).
__device__ __forceinline__ int swz(int row, int half) { return (half ^ ((row >> 2) & 1)) * 8; }

// WY x WX warps, each 4 x 8 output pixels: output tile TH x TW = 4 WY x 8 WX.
template <int C, int K, int ORD, int WY, int WX, bool NRM>
__device__ __forceinline__ void halo3(const __half* __restrict__ x, int ldx, const __half* __restrict__ w,
                                      const void* __restrict__ bias, int fb, const __half* __restrict__ res,
                                      __half* __restrict__ y, int ldy, int N, int H, int W, int act,
                                      const float2* __restrict__ stats) {
    constexpr int PL = C / 16, NJ = K / 8, NT = 32 * WY * WX, TH = 4 * WY, TW = 8 * WX, HWD = TW + 2;
    constexpr int NPIX = (TH + 2) * HWD;
    static_assert(C % 16 == 0 && K % 16 == 0, "16-channel planes, pairs of n8 tiles");
    static_assert(NT % (PL * 2) == 0, "every thread loads (and normalizes) the same 8 channels of each pixel");
    extern __shared__ __align__(16) unsigned char smem[];
    __half* Ws = reinterpret_cast<__half*>(smem);
    __half* Xs = Ws + PL * 9 * K * 16;
    const int tid = threadIdx.x, lane = tid & 31, wy = (tid >> 5) / WX, wx = (tid >> 5) % WX;
    const int txn = (W + TW - 1) / TW, tyn = (H + TH - 1) / TH, ntiles = N * tyn * txn;
    for (int i = tid; i < PL * 9 * K * 2; i += NT) {
        int hf = i & 1, t = i >> 1, n = t % K;
        t /= K;
        int tap = t % 9, pl = t / 9;
        cp16(Ws + ((pl * 9 + tap) * K + n) * 16 + swz(n, hf), w + ((long long)n * 9 + tap) * C + pl * 16 + hf * 8, true);
    }
    auto load = [&](int tile) {
        int bx = tile % txn, t = tile / txn, by = t % tyn, n = t / tyn;
        int x0 = bx * TW - 1, y0 = by * TH - 1;
        for (int i = tid; i < NPIX * PL * 2; i += NT) {
            int q = i % (PL * 2), hp = i / (PL * 2), pl = q >> 1, hf = q & 1;
            int iy = y0 + hp / HWD, ix = x0 + hp % HWD;
            bool ok = (unsigned)iy < (unsigned)H && (unsigned)ix < (unsigned)W;
            const __half* src = ok ? x + (((long long)n * H + iy) * W + ix) * ldx + pl * 16 + hf * 8 : x;
            cp16(Xs + (pl * NPIX + hp) * 16 + swz(hp, hf), src, ok);
        }
    };
    int tile = blockIdx.x;
    if (tile < ntiles) load(tile);
    cp_commit();
    int hp0[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        int m = i * 16 + (lane & 15);
        hp0[i] = (wy * 4 + m / 8) * HWD + wx * 8 + m % 8;
    }
    const int g = lane >> 2, t4 = lane & 3;
    for (; tile < ntiles; tile += gridDim.x) {
        const int bx = tile % txn, by = (tile / txn) % tyn, n = tile / txn / tyn;
        // C = 48 (1 CTA / SM): the residual is read into registers before the MMAs, so its latency hides behind them.
        // C = 32 keeps 2 CTAs / SM (80 registers); there the other CTA hides it and the 24 extra registers would not fit.
        constexpr bool PRE = ORD == 0 && C > 32;
        unsigned rr[2][2][NJ];
        if (PRE && res) {
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    int m = i * 16 + g + h * 8, oy = by * TH + wy * 4 + m / 8, ox = bx * TW + wx * 8 + m % 8;
                    bool ok = oy < H && ox < W;
                    const __half* rp = res + (((long long)n * H + (ok ? oy : 0)) * W + (ok ? ox : 0)) * K + t4 * 2;
#pragma unroll
                    for (int j = 0; j < NJ; ++j) rr[i][h][j] = *reinterpret_cast<const unsigned*>(rp + j * 8);
                }
        }
        float mu[8], rs[8];
        if (NRM) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 st = stats[n * C + (tid % (PL * 2)) * 8 + j];
                mu[j] = st.x;
                rs[j] = st.y;
            }
        }
        cp_wait<0>();
        if (NRM) {  // the units this thread copied (load's mapping), so no barrier before
            const int q = tid % (PL * 2), x0 = bx * TW - 1, y0 = by * TH - 1;
            for (int hp = tid / (PL * 2); hp < NPIX; hp += NT / (PL * 2)) {
                int iy = y0 + hp / HWD, ix = x0 + hp % HWD;
                if ((unsigned)iy >= (unsigned)H || (unsigned)ix >= (unsigned)W) continue;
                uint4* p = reinterpret_cast<uint4*>(Xs + ((q >> 1) * NPIX + hp) * 16 + swz(hp, q & 1));
                uint4 v = *p;
                __half* e = reinterpret_cast<__half*>(&v);
                float u[8], d[8], q[8];
                bool ok = true;
#pragma unroll
                for (int j = 0; j < 8; ++j) {  // normalize_silu8, weight 1, bias 0
                    u[j] = fmaf((__half2float(e[j]) - mu[j]) * rs[j], 1.f, 0.f);
                    d[j] = 1.f + expf(-u[j]);
                    q[j] = div_fast(u[j], d[j]);
                    ok &= fabsf(u[j]) >= 0x1p-30f && d[j] < 0x1p60f;
                }
                if (!ok) {  // u = 0 or tiny, or d huge: IEEE division (u / d below), as normalize_silu8 does
#pragma unroll
                    for (int j = 0; j < 8; ++j) q[j] = u[j] / d[j];
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) e[j] = __float2half_rn(q[j]);
                *p = v;
            }
        }
        __syncthreads();
        unsigned acc[2][NJ][2];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < NJ; ++j) acc[i][j][0] = acc[i][j][1] = 0u;
        constexpr int OUTER = ORD == 0 ? (PL + 1) / 2 : 9, MID = ORD == 0 ? 9 : PL, INNER = ORD == 0 ? 2 : 1;
#pragma unroll
        for (int o = 0; o < OUTER; ++o)
#pragma unroll
            for (int mi = 0; mi < MID; ++mi)
#pragma unroll
                for (int kk = 0; kk < INNER; ++kk) {
                    const int pl = ORD == 0 ? o * 2 + kk : mi, tap = ORD == 0 ? mi : o;
                    if (pl >= PL) continue;  // compile time: a half-empty last 32-channel block adds exact zeros
                    const int r = tap / 3, s = tap % 3;
                    unsigned af[2][4];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        int hp = hp0[i] + r * HWD + s;
                        ldsm4(af[i], Xs + (pl * NPIX + hp) * 16 + swz(hp, lane >> 4));
                    }
#pragma unroll
                    for (int j = 0; j < NJ; j += 2) {
                        int n = j * 8 + (lane >> 4) * 8 + (lane & 7);
                        unsigned b[4];
                        ldsm4(b, Ws + ((pl * 9 + tap) * K + n) * 16 + swz(n, (lane >> 3) & 1));
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            mma16816(acc[i][j], af[i], b[0], b[1]);
                            mma16816(acc[i][j + 1], af[i], b[2], b[3]);
                        }
                    }
                }
        __syncthreads();  // every warp is done with the tile: refill it while the epilogue runs from registers
        if (tile + gridDim.x < ntiles) load(tile + gridDim.x);
        cp_commit();
        {
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    int m = i * 16 + g + h * 8;
                    int oy = by * TH + wy * 4 + m / 8, ox = bx * TW + wx * 8 + m % 8;
                    if (oy >= H || ox >= W) continue;
                    long long pix = ((long long)n * H + oy) * W + ox;
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        int col = j * 8 + t4 * 2;
                        __half2 a = u2h(acc[i][j][h]), v;
                        if (ORD == 1) {  // gconv2
                            __half2 hb = bias ? reinterpret_cast<const __half2*>(bias)[col / 2] : __float2half2_rn(0.f);
                            v = __hadd2(a, hb);
                            if (act == 1) v = __hmax2(v, __float2half2_rn(0.f));
                            else if (act) { float2 f = __half22float2(v); v = __floats2half2_rn(act_r3(f.x, act), act_r3(f.y, act)); }
                        } else {  // conv_fused
                            float2 f = __half22float2(a);
                            if (bias) {
                                float2 b = fb ? reinterpret_cast<const float2*>(bias)[col / 2]
                                              : __half22float2(reinterpret_cast<const __half2*>(bias)[col / 2]);
                                f.x += b.x;
                                f.y += b.y;
                            }
                            if (res) {
                                float2 r2 = __half22float2(PRE ? u2h(rr[i][h][j]) : *reinterpret_cast<const __half2*>(res + pix * K + col));
                                f.x += r2.x;
                                f.y += r2.y;
                            }
                            v = __halves2half2(__float2half(act_cutlass(f.x, act)), __float2half(act_cutlass(f.y, act)));
                        }
                        *reinterpret_cast<__half2*>(y + pix * ldy + col) = v;
                    }
                }
        }
    }
    cp_wait<0>();
}

#define HALO3(C, K, ORD, WY, WX, NRM, SFX)                                                                                 \
    extern "C" __global__ void __launch_bounds__(32 * WY * WX) halo3_c##C##_k##K##_o##ORD##_w##WY##x##WX##SFX(        \
        const __half* x, int ldx, const __half* w, const void* bias, int fb, const __half* res, __half* y, int ldy,       \
        int N, int H, int W, int act, const float2* stats) {                                                               \
        halo3<C, K, ORD, WY, WX, NRM>(x, ldx, w, bias, fb, res, y, ldy, N, H, W, act, stats);                              \
    }
// 4 x 3 warps (16 x 24 pixels) was the fastest of 8x1, 4x2, 4x3, 6x2 on HRNet's shapes (results/kgap_trt/hrnet_halo)
HALO3(32, 32, 0, 4, 3, false, )
HALO3(32, 32, 1, 4, 3, false, )
HALO3(48, 48, 0, 4, 3, false, )
HALO3(48, 48, 1, 4, 3, false, )
HALO3(48, 48, 0, 4, 3, true, _n)  // WAFT-Stereo resconv: IN + SiLU -> conv

// up_add: HRNet's fuse layers. y = relu?(((a + up(t0, s0)) + up(t1, s1)) + ...) for up to 4 terms, up(t, s) the
// nearest upsampling by an integer s (s = 1: a plain add). The bits of the chain it replaces (cnn.add_upsampled /
// torch add nodes, then torch.relu): each add is float(v) + float(t) rounded to half in turn, ReLU is torch's
// clamp_min (v < 0 ? 0 : v: NaN and -0 kept; fmaxf would turn -0 into +0). NHWC fp16, 8 channels per thread
// (C % 8 == 0, pixel strides % 8 == 0, 16-byte aligned); a term's map is [N, H / s, W / s] with its own pixel
// stride. grid (ceil(W * C / 8 / 256), N * H).
extern "C" __global__ void __launch_bounds__(256) up_add(
    __half* y, int ldy, const __half* a, int lda, const __half* t0, int ld0, int s0, const __half* t1, int ld1, int s1,
    const __half* t2, int ld2, int s2, const __half* t3, int ld3, int s3, int nt, int H, int W, int C, int relu) {
    const int c8 = C >> 3;
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= W * c8) return;
    const int x = i / c8, c = (i - x * c8) * 8;
    const int row = blockIdx.y, n = row / H, yy = row - n * H;
    const long long pix = static_cast<long long>(row) * W + x;
    uint4 va = *reinterpret_cast<const uint4*>(a + pix * lda + c);
    __half2* h = reinterpret_cast<__half2*>(&va);
    const __half* ts[4] = {t0, t1, t2, t3};
    const int lds[4] = {ld0, ld1, ld2, ld3}, ss[4] = {s0, s1, s2, s3};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < nt) {
            const int s = ss[k];
            const long long q = (static_cast<long long>(n) * (H / s) + yy / s) * (W / s) + x / s;
            const uint4 vb = *reinterpret_cast<const uint4*>(ts[k] + q * lds[k] + c);
            const __half2* hb = reinterpret_cast<const __half2*>(&vb);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fa = __half22float2(h[j]), fb = __half22float2(hb[j]);
                h[j] = __floats2half2_rn(fa.x + fb.x, fa.y + fb.y);
            }
        }
    }
    if (relu) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(h[j]);
            h[j] = __floats2half2_rn(f.x < 0.f ? 0.f : f.x, f.y < 0.f ? 0.f : f.y);  // NaN and -0 pass, as in torch
        }
    }
    *reinterpret_cast<uint4*>(y + pix * ldy + c) = va;
}
