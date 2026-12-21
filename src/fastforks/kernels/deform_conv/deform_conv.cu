// Fused (modulated) deformable convolution, fp16 NHWC in / out, fp32 sampling and accumulation.
//
// One block computes a tile of TM output pixels x TN output channels as an implicit GEMM over (tap, input channel):
// per tap it derives the bilinear corners and weights of every (pixel, deformable group) from the offset / mask
// tensor (mask = mscale * sigmoid(logit)), gathers the input channels of a KC chunk in fp32, scales them and stores
// fp16 columns in shared memory, then multiplies them with the tap's weight slice on tensor cores (WMMA, fp32
// accumulate). Epilogue: y = act(acc * s + t), s / t fp32 per output channel (optional). Nothing but the output goes
// to global memory: no column buffer.
//
// Math as mmdetection's modulated_deform_conv / torch.nn.functional.grid_sample(align_corners=True, zeros): sample
// (ho * sh - ph + i * dh + dy, wo * sw - pw + j * dw + dx); a corner outside the image contributes zero.
//
// Layouts:
//   x  [B, H, W, C] fp16, pixel stride xps (channels contiguous; xps % 8 == 0, 16-byte aligned)
//   om [B, Ho, Wo, *] fp16, pixel stride omps: channel (g * K + k) * 2 + {0: dy, 1: dx}, then (modulated) the mask
//      logits at dg * 2 * K + g * K + k
//   w  [K * C, Op] fp16 (row = tap * C + c, Op = O rounded up to 16, zero columns)
//   y  [B, Ho, Wo, O] fp16, pixel stride yps
// Requirements (checked by the Python wrapper): C % 16 == 0, (C / dg) % 8 == 0, dg <= DGMAX.
#include <cuda_fp16.h>
#include <mma.h>
#include <stdint.h>

using namespace nvcuda;

// 8 warps as WM rows x 8 / WM columns of warp tiles of 16 * FR pixels x 16 * FC channels: block tile TM x TN =
// 16 * FR * WM x 16 * FC * 8 / WM. deform_conv_fwd: 128 x 128 (8 x 1 warps of 16 x 128); deform_conv_fwd_n256:
// 64 x 256 (2 x 4 warps of 32 x 64: each pixel sampled once for 256 output channels, 6 fragment loads per 8 MMAs).
// deform_conv_fwd_n64 / _n32ft: 128 x 64 / 128 x 32 for narrow layers (Orin: 128 x 128 blocks with 32 or 64 output
// channels use 43 KB of shared memory for a quarter / half of the MMAs; 32 x 32 at 1056 x 1536 74 -> 43 ms). FT
// ("fused taps"): each sampling thread derives its pixel's corners itself instead of a shared tap table and its
// barrier (faster at C <= 32, where a pixel's channels are a few vectors; bit-identical either way).
// Discrete GPUs (deform_conv_body_pipe: the next step's corners and weight rows load while the tensor cores work):
// deform_conv_fwd_m64n64 / _m32: 64 x 64 (4 x 2 warps of 16 x 32) / 32 x 128 (2 x 4 warps of 16 x 32), 4 blocks per
// SM: 64-channel layers (64 x 64 blocks waste no MMAs and fill the SMs at 2x the blocks) and outputs too small to fill
// the SMs with 128-pixel blocks; deform_conv_fwd_n256p: the n256 tile (RTX 5060 Ti: BiRefNet's 7 x 7 64 -> 256 layer
// at 256 x 256 4.39 -> 3.82 ms; a 3 x 3 64 -> 64 layer at 36 k pixels on m64n64 232 -> 174 us).
// All variants accumulate every output in the same order: bit-identical.
#define KC 32
#define NT 256
#define DGMAX 4
#define LDA (KC + 8)

struct __align__(16) Tap {
  int i[4];    // pixel index (b * H + y) * W + x of the corners 00, 01, 10, 11 (0 if outside)
  float w[4];  // bilinear weight * mask (0 if outside)
};

__device__ __forceinline__ void fma8(float* acc, uint4 v, float wt) {
  const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    float2 f = __half22float2(h[q]);
    acc[2 * q] += wt * f.x;
    acc[2 * q + 1] += wt * f.y;
  }
}

// the bilinear corners and weights (times the mask) of pixel p, deformable group g, tap `tap`
__device__ __forceinline__ Tap make_tap(const __half* __restrict__ om, long long p, long long P, int g, int tap, int K,
                                        int H, int W, int Ho, int Wo, int omps, int sh, int sw, int ph, int pw, int dh,
                                        int dw, int kw, int dg, int modulated, float mscale) {
  const int ki = tap / kw, kj = tap - ki * kw;
  Tap tp;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    tp.i[q] = 0;
    tp.w[q] = 0.f;
  }
  if (p < P) {
    const int wo = (int)(p % Wo);
    const long long r = p / Wo;
    const int ho = (int)(r % Ho);
    const int b = (int)(r / Ho);
    const __half* o = om + p * omps;
    const float dy = __half2float(o[(g * K + tap) * 2]);
    const float dx = __half2float(o[(g * K + tap) * 2 + 1]);
    float m = 1.f;
    if (modulated) m = mscale / (1.f + __expf(-__half2float(o[dg * 2 * K + g * K + tap])));
    const float py = fminf(fmaxf((float)(ho * sh - ph + ki * dh) + dy, -2.f), (float)H + 1.f);
    const float px = fminf(fmaxf((float)(wo * sw - pw + kj * dw) + dx, -2.f), (float)W + 1.f);
    const float fy = floorf(py), fx = floorf(px);
    const int y0 = (int)fy, x0 = (int)fx;
    const float ly = py - fy, lx = px - fx;
    const float wy[2] = {1.f - ly, ly}, wx[2] = {1.f - lx, lx};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int yy = y0 + (q >> 1), xx = x0 + (q & 1);
      if (yy >= 0 && yy < H && xx >= 0 && xx < W) {
        tp.i[q] = (b * H + yy) * W + xx;
        tp.w[q] = wy[q >> 1] * wx[q & 1] * m;
      }
    }
  }
  return tp;
}

// make_tap's arithmetic from the pixel's precomputed terms: o = its offset row (null: no pixel), bh = b * H,
// yb = ho * sh - ph, xb = wo * sw - pw (the same integers and floats as make_tap: bit-identical)
__device__ __forceinline__ Tap tap_at(const __half* o, int bh, int yb, int xb, int g, int tap, int K, int H, int W,
                                      int dh, int dw, int kw, int dg, int modulated, float mscale) {
  const int ki = tap / kw, kj = tap - ki * kw;
  Tap tp;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    tp.i[q] = 0;
    tp.w[q] = 0.f;
  }
  if (o) {
    const float dy = __half2float(o[(g * K + tap) * 2]);
    const float dx = __half2float(o[(g * K + tap) * 2 + 1]);
    float m = 1.f;
    if (modulated) m = mscale / (1.f + __expf(-__half2float(o[dg * 2 * K + g * K + tap])));
    const float py = fminf(fmaxf((float)(yb + ki * dh) + dy, -2.f), (float)H + 1.f);
    const float px = fminf(fmaxf((float)(xb + kj * dw) + dx, -2.f), (float)W + 1.f);
    const float fy = floorf(py), fx = floorf(px);
    const int y0 = (int)fy, x0 = (int)fx;
    const float ly = py - fy, lx = px - fx;
    const float wy[2] = {1.f - ly, ly}, wx[2] = {1.f - lx, lx};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int yy = y0 + (q >> 1), xx = x0 + (q & 1);
      if (yy >= 0 && yy < H && xx >= 0 && xx < W) {
        tp.i[q] = (bh + yy) * W + xx;
        tp.w[q] = wy[q >> 1] * wx[q & 1] * m;
      }
    }
  }
  return tp;
}

template <int TM, int TN>
struct Tiles {
  __half a[TM * LDA];
  __half b[KC * (TN + 8)];
};

template <int WM, int FR, int FC, bool FT>
__device__ __forceinline__ void deform_conv_body(
    const __half* __restrict__ x, const __half* __restrict__ om, const __half* __restrict__ w,
    const float* __restrict__ s, const float* __restrict__ t, __half* __restrict__ y, int B, int H, int W, int C,
    int xps, int Ho, int Wo, int omps, int O, int Op, int yps, int sh, int sw, int ph, int pw, int dh, int dw, int kh,
    int kw, int dg, int modulated, float mscale, int act) {
  constexpr int TM = 16 * FR * WM, TN = 16 * FC * (8 / WM), LDB = TN + 8;
  __shared__ __align__(32) Tiles<TM, TN> sm;
  __shared__ Tap taps[FT ? 1 : TM * DGMAX];  // FT: each sampling thread derives its taps itself
  __shared__ __align__(32) float stage[8][16 * 16];

  const int K = kh * kw;
  const int cg = C / dg;
  const long long P = (long long)B * Ho * Wo;
  const long long p0 = (long long)blockIdx.x * TM;
  const int n0 = blockIdx.y * TN;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int wm = warp % WM, wn = warp / WM;     // warp tile row, column
  const int nfb = min(TN, Op - n0) >> 4;         // column fragments of the block
  const int nf = max(0, min(FC, nfb - wn * FC));  // ... of this warp

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[FR][FC];
#pragma unroll
  for (int r = 0; r < FR; ++r)
#pragma unroll
    for (int j = 0; j < FC; ++j) wmma::fill_fragment(acc[r][j], 0.f);

  for (int tap = 0; tap < K; ++tap) {
    if (!FT) {
      __syncthreads();
      for (int e = threadIdx.x; e < TM * dg; e += NT) {
        const int pl = e / dg, g = e - pl * dg;
        taps[pl * DGMAX + g] = make_tap(om, p0 + pl, P, g, tap, K, H, W, Ho, Wo, omps, sh, sw, ph, pw, dh, dw, kw, dg,
                                        modulated, mscale);
      }
    }

    for (int c0 = 0; c0 < C; c0 += KC) {
      const int kc = min(KC, C - c0);
      __syncthreads();
      const int nv = kc >> 3;
      for (int e = threadIdx.x; e < TM * nv; e += NT) {
        const int pl = e / nv, v = e - pl * nv;
        const int c = c0 + v * 8;
        const Tap tp = FT ? make_tap(om, p0 + pl, P, c / cg, tap, K, H, W, Ho, Wo, omps, sh, sw, ph, pw, dh, dw, kw, dg,
                                     modulated, mscale)
                          : taps[pl * DGMAX + c / cg];
        float a8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int q = 0; q < 4; ++q)
          if (tp.w[q] != 0.f) fma8(a8, __ldg(reinterpret_cast<const uint4*>(x + (long long)tp.i[q] * xps + c)), tp.w[q]);
        uint4 pk;
        __half2* h = reinterpret_cast<__half2*>(&pk);
#pragma unroll
        for (int q = 0; q < 4; ++q) h[q] = __floats2half2_rn(a8[2 * q], a8[2 * q + 1]);
        *reinterpret_cast<uint4*>(&sm.a[pl * LDA + v * 8]) = pk;
      }
      const int nvb = nfb * 2;
      const __half* wt = w + (long long)(tap * C + c0) * Op + n0;
      for (int e = threadIdx.x; e < kc * nvb; e += NT) {
        const int r = e / nvb, v = e - r * nvb;
        *reinterpret_cast<uint4*>(&sm.b[r * LDB + v * 8]) =
            __ldg(reinterpret_cast<const uint4*>(wt + (long long)r * Op + v * 8));
      }
      __syncthreads();
      for (int kk = 0; kk < kc; kk += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[FR];
#pragma unroll
        for (int r = 0; r < FR; ++r) wmma::load_matrix_sync(fa[r], &sm.a[(wm * FR + r) * 16 * LDA + kk], LDA);
#pragma unroll
        for (int j = 0; j < FC; ++j) {
          if (j < nf) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
            wmma::load_matrix_sync(fb, &sm.b[kk * LDB + (wn * FC + j) * 16], LDB);
#pragma unroll
            for (int r = 0; r < FR; ++r) wmma::mma_sync(acc[r][j], fa[r], fb, acc[r][j]);
          }
        }
      }
    }
  }

  // epilogue: per warp, one 16 x 16 fragment at a time; lane -> row lane / 2, columns (lane & 1) * 8 .. + 8
  const int row = lane >> 1, cb = (lane & 1) * 8;
  const bool vec = (O % 8 == 0) && (yps % 8 == 0) && ((reinterpret_cast<uintptr_t>(y) & 15) == 0);
#pragma unroll
  for (int fj = 0; fj < FR * FC; ++fj) {
    const int r = fj / FC, j = fj % FC;
    if (j >= nf) continue;
    const long long p = p0 + (wm * FR + r) * 16 + row;
    wmma::store_matrix_sync(stage[warp], acc[r][j], 16, wmma::mem_row_major);
    __syncwarp();
    const int nb = n0 + (wn * FC + j) * 16 + cb;
    if (p < P && nb < O) {
      float f[8];
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int n = min(nb + u, O - 1);
        float val = stage[warp][row * 16 + cb + u];
        if (s) val *= s[n];
        if (t) val += t[n];
        if (act == 1) val = fmaxf(val, 0.f);
        f[u] = val;
      }
      if (vec) {
        uint4 pk;
        __half2* h = reinterpret_cast<__half2*>(&pk);
#pragma unroll
        for (int q = 0; q < 4; ++q) h[q] = __floats2half2_rn(f[2 * q], f[2 * q + 1]);
        *reinterpret_cast<uint4*>(y + p * yps + nb) = pk;
      } else {
        for (int u = 0; u < 8 && nb + u < O; ++u) y[p * yps + nb + u] = __float2half_rn(f[u]);
      }
    }
    __syncwarp();
  }
}

// Pipelined body (discrete GPUs): the next (tap, chunk) step's input corners and weight rows are loaded into registers
// while the tensor cores work on the current step, and each sampling thread derives its pixel's taps itself (as FT,
// from pixel terms computed once: no tap table, no barrier per tap, no 64-bit division per step). The same sums in
// the same order as deform_conv_body: bit-identical.
template <int WM, int FR, int FC>
__device__ __forceinline__ void deform_conv_body_pipe(
    const __half* __restrict__ x, const __half* __restrict__ om, const __half* __restrict__ w,
    const float* __restrict__ s, const float* __restrict__ t, __half* __restrict__ y, int B, int H, int W, int C,
    int xps, int Ho, int Wo, int omps, int O, int Op, int yps, int sh, int sw, int ph, int pw, int dh, int dw, int kh,
    int kw, int dg, int modulated, float mscale, int act) {
  constexpr int TM = 16 * FR * WM, TN = 16 * FC * (8 / WM), LDB = TN + 8;
  constexpr int NV = KC / 8, BV = TN / 8;
  constexpr int IPT = (TM * NV + NT - 1) / NT, BPT = (KC * BV + NT - 1) / NT;
  __shared__ __align__(32) Tiles<TM, TN> sm;
  __shared__ __align__(32) float stage[8][16 * 16];

  const int K = kh * kw;
  const int cg = C / dg;
  const long long P = (long long)B * Ho * Wo;
  const long long p0 = (long long)blockIdx.x * TM;
  const int n0 = blockIdx.y * TN;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int wm = warp % WM, wn = warp / WM;
  const int nfb = min(TN, Op - n0) >> 4;
  const int nf = max(0, min(FC, nfb - wn * FC));
  const int nvb = nfb * 2;
  const int nch = (C + KC - 1) / KC, steps = K * nch;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[FR][FC];
#pragma unroll
  for (int r = 0; r < FR; ++r)
#pragma unroll
    for (int j = 0; j < FC; ++j) wmma::fill_fragment(acc[r][j], 0.f);

  uint4 cv[IPT][4];
  float cw[IPT][4];
  uint4 bv[BPT];
  const __half* orow[IPT];
  int pbh[IPT], pyb[IPT], pxb[IPT];
#pragma unroll
  for (int i = 0; i < IPT; ++i) {  // the item's pixel: the same for every step
    const long long p = p0 + (threadIdx.x + i * NT) / NV;
    orow[i] = nullptr;
    pbh[i] = pyb[i] = pxb[i] = 0;
    if ((threadIdx.x + i * NT) / NV < TM && p < P) {
      const int wo = (int)(p % Wo);
      const long long r = p / Wo;
      const int ho = (int)(r % Ho);
      orow[i] = om + p * omps;
      pbh[i] = (int)(r / Ho) * H;
      pyb[i] = ho * sh - ph;
      pxb[i] = wo * sw - pw;
    }
  }
  const uint4 zero = make_uint4(0, 0, 0, 0);

  auto load = [&](int st) {
    const int tap = st / nch, c0 = (st - tap * nch) * KC, nv = min(KC, C - c0) >> 3, kc = min(KC, C - c0);
#pragma unroll
    for (int i = 0; i < IPT; ++i) {
      const int e = threadIdx.x + i * NT, pl = e / NV, v = e - pl * NV;
#pragma unroll
      for (int q = 0; q < 4; ++q) cw[i][q] = 0.f;
      if (pl < TM && v < nv) {
        const int c = c0 + v * 8;
        const Tap tp = tap_at(orow[i], pbh[i], pyb[i], pxb[i], c / cg, tap, K, H, W, dh, dw, kw, dg, modulated, mscale);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          cw[i][q] = tp.w[q];
          cv[i][q] = tp.w[q] != 0.f ? __ldg(reinterpret_cast<const uint4*>(x + (long long)tp.i[q] * xps + c)) : zero;
        }
      }
    }
    const __half* wt = w + (long long)(tap * C + c0) * Op + n0;
#pragma unroll
    for (int j = 0; j < BPT; ++j) {
      const int e = threadIdx.x + j * NT, r = e / BV, v = e - r * BV;
      bv[j] = (r < kc && v < nvb) ? __ldg(reinterpret_cast<const uint4*>(wt + (long long)r * Op + v * 8)) : zero;
    }
  };
  auto store = [&](int st) {
    const int c0 = (st % nch) * KC, nv = min(KC, C - c0) >> 3, kc = min(KC, C - c0);
#pragma unroll
    for (int i = 0; i < IPT; ++i) {
      const int e = threadIdx.x + i * NT, pl = e / NV, v = e - pl * NV;
      if (pl < TM && v < nv) {
        float a8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int q = 0; q < 4; ++q)
          if (cw[i][q] != 0.f) fma8(a8, cv[i][q], cw[i][q]);
        uint4 pk;
        __half2* h = reinterpret_cast<__half2*>(&pk);
#pragma unroll
        for (int q = 0; q < 4; ++q) h[q] = __floats2half2_rn(a8[2 * q], a8[2 * q + 1]);
        *reinterpret_cast<uint4*>(&sm.a[pl * LDA + v * 8]) = pk;
      }
    }
#pragma unroll
    for (int j = 0; j < BPT; ++j) {
      const int e = threadIdx.x + j * NT, r = e / BV, v = e - r * BV;
      if (r < kc && v < nvb) *reinterpret_cast<uint4*>(&sm.b[r * LDB + v * 8]) = bv[j];
    }
  };

  load(0);
  for (int st = 0; st < steps; ++st) {
    const int kc = min(KC, C - (st % nch) * KC);
    __syncthreads();
    store(st);
    __syncthreads();
    if (st + 1 < steps) load(st + 1);
    for (int kk = 0; kk < kc; kk += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[FR];
#pragma unroll
      for (int r = 0; r < FR; ++r) wmma::load_matrix_sync(fa[r], &sm.a[(wm * FR + r) * 16 * LDA + kk], LDA);
#pragma unroll
      for (int j = 0; j < FC; ++j) {
        if (j < nf) {
          wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
          wmma::load_matrix_sync(fb, &sm.b[kk * LDB + (wn * FC + j) * 16], LDB);
#pragma unroll
          for (int r = 0; r < FR; ++r) wmma::mma_sync(acc[r][j], fa[r], fb, acc[r][j]);
        }
      }
    }
  }

  const int row = lane >> 1, cb = (lane & 1) * 8;
  const bool vec = (O % 8 == 0) && (yps % 8 == 0) && ((reinterpret_cast<uintptr_t>(y) & 15) == 0);
#pragma unroll
  for (int fj = 0; fj < FR * FC; ++fj) {
    const int r = fj / FC, j = fj % FC;
    if (j >= nf) continue;
    const long long p = p0 + (wm * FR + r) * 16 + row;
    wmma::store_matrix_sync(stage[warp], acc[r][j], 16, wmma::mem_row_major);
    __syncwarp();
    const int nb = n0 + (wn * FC + j) * 16 + cb;
    if (p < P && nb < O) {
      float f[8];
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int n = min(nb + u, O - 1);
        float val = stage[warp][row * 16 + cb + u];
        if (s) val *= s[n];
        if (t) val += t[n];
        if (act == 1) val = fmaxf(val, 0.f);
        f[u] = val;
      }
      if (vec) {
        uint4 pk;
        __half2* h = reinterpret_cast<__half2*>(&pk);
#pragma unroll
        for (int q = 0; q < 4; ++q) h[q] = __floats2half2_rn(f[2 * q], f[2 * q + 1]);
        *reinterpret_cast<uint4*>(y + p * yps + nb) = pk;
      } else {
        for (int u = 0; u < 8 && nb + u < O; ++u) y[p * yps + nb + u] = __float2half_rn(f[u]);
      }
    }
    __syncwarp();
  }
}

#define DEFORM_ARGS                                                                                                   \
  const __half *__restrict__ x, const __half *__restrict__ om, const __half *__restrict__ w,                          \
      const float *__restrict__ s, const float *__restrict__ t, __half *__restrict__ y, int B, int H, int W, int C,   \
      int xps, int Ho, int Wo, int omps, int O, int Op, int yps, int sh, int sw, int ph, int pw, int dh, int dw,      \
      int kh, int kw, int dg, int modulated, float mscale, int act
#define DEFORM_PASS \
  x, om, w, s, t, y, B, H, W, C, xps, Ho, Wo, omps, O, Op, yps, sh, sw, ph, pw, dh, dw, kh, kw, dg, modulated, mscale, act

extern "C" __global__ void __launch_bounds__(NT) deform_conv_fwd(DEFORM_ARGS) { deform_conv_body<8, 1, 8, false>(DEFORM_PASS); }
extern "C" __global__ void __launch_bounds__(NT) deform_conv_fwd_n256(DEFORM_ARGS) { deform_conv_body<2, 2, 4, false>(DEFORM_PASS); }
extern "C" __global__ void __launch_bounds__(NT) deform_conv_fwd_n32ft(DEFORM_ARGS) { deform_conv_body<8, 1, 2, true>(DEFORM_PASS); }
extern "C" __global__ void __launch_bounds__(NT) deform_conv_fwd_n64(DEFORM_ARGS) { deform_conv_body<8, 1, 4, false>(DEFORM_PASS); }
extern "C" __global__ void __launch_bounds__(NT, 4) deform_conv_fwd_m64n64(DEFORM_ARGS) { deform_conv_body_pipe<4, 1, 2>(DEFORM_PASS); }
extern "C" __global__ void __launch_bounds__(NT, 4) deform_conv_fwd_m32(DEFORM_ARGS) { deform_conv_body_pipe<2, 1, 2>(DEFORM_PASS); }
extern "C" __global__ void __launch_bounds__(NT) deform_conv_fwd_n256p(DEFORM_ARGS) { deform_conv_body_pipe<2, 2, 4>(DEFORM_PASS); }

// AANet's adaptive cross-scale fusion for one output scale: y = act(x + up(e1) + up(e2) + up(e3)), the terms added
// in that order in float32 and rounded to fp16 once (upstream: an fp16 bilinear upsample, an fp16 add per term and an
// fp16 LeakyReLU, five full-size passes). Channels-last fp16 `[N, H, W, C]` x / y and `[N, hk, wk, C]` terms
// (unused: null), C % 8 == 0; `up` is bilinear with align_corners=False (PyTorch's half-pixel source index, clamped
// at 0; an equal-size term reads its pixel). act 0: none, 1: ReLU, 2: LeakyReLU(slope). One thread per 8 channels.
__device__ __forceinline__ void up_add8(float* acc, const __half* e, int n, int y, int x, int H, int W, int h, int w,
                                        int C, int c0) {
    float sy = fmaxf((y + .5f) * (float(h) / H) - .5f, 0.f), sx = fmaxf((x + .5f) * (float(w) / W) - .5f, 0.f);
    int y0 = int(sy), x0 = int(sx);
    int y1 = y0 + (y0 < h - 1), x1 = x0 + (x0 < w - 1);
    float ly = sy - y0, lx = sx - x0, hy = 1.f - ly, hx = 1.f - lx;
    const __half* base = e + static_cast<long long>(n) * h * w * C + c0;
    uint4 r00 = *reinterpret_cast<const uint4*>(base + (static_cast<long long>(y0) * w + x0) * C);
    uint4 r01 = *reinterpret_cast<const uint4*>(base + (static_cast<long long>(y0) * w + x1) * C);
    uint4 r10 = *reinterpret_cast<const uint4*>(base + (static_cast<long long>(y1) * w + x0) * C);
    uint4 r11 = *reinterpret_cast<const uint4*>(base + (static_cast<long long>(y1) * w + x1) * C);
    const __half* p00 = reinterpret_cast<const __half*>(&r00);
    const __half* p01 = reinterpret_cast<const __half*>(&r01);
    const __half* p10 = reinterpret_cast<const __half*>(&r10);
    const __half* p11 = reinterpret_cast<const __half*>(&r11);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float v = hy * (hx * __half2float(p00[k]) + lx * __half2float(p01[k])) +
                  ly * (hx * __half2float(p10[k]) + lx * __half2float(p11[k]));
        acc[k] += v;
    }
}

extern "C" __global__ void upsum_act(__half* out, const __half* x, const __half* e1, const __half* e2,
                                     const __half* e3, int N, int H, int W, int C, int h1, int w1, int h2, int w2,
                                     int h3, int w3, int act, float slope) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    int cv = C / 8;
    long long total = static_cast<long long>(N) * H * W * cv;
    if (i >= total) return;
    int c0 = static_cast<int>(i % cv) * 8;
    long long p = i / cv;
    int xx = static_cast<int>(p % W), yy = static_cast<int>((p / W) % H), n = static_cast<int>(p / (static_cast<long long>(W) * H));
    uint4 raw = *reinterpret_cast<const uint4*>(x + p * C + c0);
    const __half* px = reinterpret_cast<const __half*>(&raw);
    float acc[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = __half2float(px[k]);
    if (e1) up_add8(acc, e1, n, yy, xx, H, W, h1, w1, C, c0);
    if (e2) up_add8(acc, e2, n, yy, xx, H, W, h2, w2, C, c0);
    if (e3) up_add8(acc, e3, n, yy, xx, H, W, h3, w3, C, c0);
    uint4 o;
    __half2* po = reinterpret_cast<__half2*>(&o);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float a = acc[2 * k], b = acc[2 * k + 1];
        if (act == 1) { a = fmaxf(a, 0.f); b = fmaxf(b, 0.f); }
        else if (act == 2) { a = a > 0.f ? a : a * slope; b = b > 0.f ? b : b * slope; }
        po[k] = __floats2half2_rn(a, b);
    }
    *reinterpret_cast<uint4*>(out + p * C + c0) = o;
}
