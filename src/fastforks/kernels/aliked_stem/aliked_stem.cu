// ALIKED-n16's full-resolution stem and score head in float32 (fastforks; FlexGlue's and LightGlue's keypoint detector).
//
// aliked_stem_f32: block1 (3x3 conv 3->16, BatchNorm, SELU, 3x3 conv 16->16, BatchNorm, SELU) of the replicate-padded
//   image, its 2x2 average pool (block2's input) and the first level's score-head term
//   score_head[0][:, :32] . SELU(conv1(x1)) (8 channels). One 128-thread block per 16 x 32 tile; each thread owns a
//   2 x 2 pixel quad. The first convolution runs in four passes of 4 channels over the tile plus a 1-pixel halo, the
//   second accumulates the passes' input channels in registers in order (the FMA order of one pass over 16 channels).
// aliked_stem_fine_f32: the same arithmetic for the float16 ALIKED with descriptors (LightGlue): writes the pool in
//   float16 channels last (block2's input) and the first level SELU(conv1(x1)) itself in float16 channels last (the
//   descriptors read it) besides the first level's score-head term.
// aliked_score_f32: the score-head input (first level + the coarse levels' 8-channel terms upsampled bilinearly,
//   align_corners), SELU, three 3x3 convolutions (8->4->4->1) with SELU, sigmoid; writes the unpadded score map. The
//   input is built 2 channels at a time and the first convolution accumulates across the passes in registers.
// The passes keep the shared memory small: 3 stem / 4 score blocks per SM instead of 2.
// aliked_nms_f32: ALIKED's simple_nms of the score map (radius 2) in one pass per 32 x 32 tile, bit for bit.
//
// Plain float32 FMA arithmetic; the zero padding of every convolution sits at the padded image's border.
#include <cuda_fp16.h>

#include <cstdint>

namespace {

constexpr float kSeluScale = 1.0507009873554805f;
constexpr float kSeluNeg = 1.6732632423543772f * 1.0507009873554805f;  // PyTorch's float alpha * scale

__device__ __forceinline__ float selu(float x) { return x <= 0.f ? expm1f(x) * kSeluNeg : x * kSeluScale; }

// ---- stem -------------------------------------------------------------------------------------------------------
constexpr int TH = 16, TW = 32;          // output tile (padded-image pixels)
constexpr int AH = TH + 2, AW = TW + 2;  // block1.conv1 output tile (conv2's input, 1-pixel halo)
constexpr int IH = TH + 4, IW = TW + 4;  // image tile (2-pixel halo)
constexpr int CP = 4;                    // block1.conv1 channels per pass

// packed stem parameters (float offsets)
constexpr int P_W1 = 0;                // [3 * 9][16]: block1.conv1 [ci * 9 + tap][oc]
constexpr int P_S1 = P_W1 + 27 * 16;   // [16] bn1 scale
constexpr int P_T1 = P_S1 + 16;        // [16] bn1 shift
constexpr int P_W2 = P_T1 + 16;        // [16][9][16]: block1.conv2 [ci][tap][oc]
constexpr int P_S2 = P_W2 + 16 * 9 * 16;
constexpr int P_T2 = P_S2 + 16;
constexpr int P_WL = P_T2 + 16;        // [32][16]: conv1 (first level projection) [j][c]
constexpr int P_WS = P_WL + 32 * 16;   // [32][8]: score_head[0] first-level slice [j][k]
constexpr int P_STEM = P_WS + 32 * 8;  // 3568

// ---- score head -------------------------------------------------------------------------------------------------
constexpr int SH = 16, SW = 32;          // output tile (padded-image pixels)
constexpr int H0 = SH + 6, W0 = SW + 6;  // SELU(score-head input), 3-pixel halo
constexpr int H1 = SH + 4, W1 = SW + 4;  // after the first 3x3 conv
constexpr int H2 = SH + 2, W2 = SW + 2;  // after the second
constexpr int Q_C1 = 0;                  // [8][9][4]: score_head[2] [ci][tap][oc]
constexpr int Q_C2 = Q_C1 + 8 * 9 * 4;   // [4][9][4]: score_head[4]
constexpr int Q_C3 = Q_C2 + 4 * 9 * 4;   // [4][9]: score_head[6]
constexpr int Q_ALL = Q_C3 + 4 * 9;      // 468
constexpr int CS = 2;                    // score-head input channels per pass

struct Axis {
  int i0, i1;
  float l0, l1;
};

// upsample_bilinear2d (align_corners=True) along one axis: source taps and weights of destination index `dst`
__device__ __forceinline__ Axis axis(int dst, int in, int out) {
  const float scale = out > 1 ? static_cast<float>(in - 1) / static_cast<float>(out - 1) : 0.f;
  const float r = scale * static_cast<float>(dst);
  Axis a;
  a.i0 = static_cast<int>(r);
  a.i1 = a.i0 + (a.i0 < in - 1 ? 1 : 0);
  a.l1 = r - static_cast<float>(a.i0);
  a.l0 = 1.f - a.l1;
  return a;
}

__device__ __forceinline__ float bilinear(const float* __restrict__ p, int w, const Axis& y, const Axis& x) {
  return y.l0 * (x.l0 * p[y.i0 * w + x.i0] + x.l1 * p[y.i0 * w + x.i1]) +
         y.l1 * (x.l0 * p[y.i1 * w + x.i0] + x.l1 * p[y.i1 * w + x.i1]);
}

}  // namespace

namespace {

// image [B, 3, h, w] (unpadded, contiguous); the padded image is hp x wp (multiples of 32) with the original at
// (pad_top, pad_left), replicate padding. score1 [B, 8, hp, wp]; pooled [B, 16, hp / 2, wp / 2], or with kFine
// pooled_h [B, hp / 2, wp / 2, 16] and fine [B, hp, wp, 32] in float16. grid (wp / 32, hp / 16, B), block 128.
template <bool kFine>
__device__ __forceinline__ void stem(const float* __restrict__ image, int h, int w, int pad_top, int pad_left, int hp,
                                     int wp, const float* __restrict__ params, float* __restrict__ pooled,
                                     __half* __restrict__ pooled_h, float* __restrict__ score1,
                                     __half* __restrict__ fine) {
  __shared__ __align__(16) float wsm[P_STEM];
  __shared__ float img[3][IH][IW];
  __shared__ __align__(16) float act[CP][AH][AW];
  const int tid = threadIdx.x;
  const int b = blockIdx.z;
  const int y0 = blockIdx.y * TH, x0 = blockIdx.x * TW;

  for (int i = tid; i < P_STEM; i += 128) wsm[i] = params[i];
  const float* __restrict__ im = image + static_cast<size_t>(b) * 3 * h * w;
  for (int i = tid; i < 3 * IH * IW; i += 128) {
    const int c = i / (IH * IW), r = (i / IW) % IH, col = i % IW;
    const int py = y0 - 2 + r, px = x0 - 2 + col;
    float v = 0.f;  // block1.conv1's zero padding outside the padded image
    if (py >= 0 && py < hp && px >= 0 && px < wp) {
      const int sy = min(max(py - pad_top, 0), h - 1), sx = min(max(px - pad_left, 0), w - 1);
      v = im[(static_cast<size_t>(c) * h + sy) * w + sx];
    }
    img[c][r][col] = v;
  }

  const int qx = tid % 16, qy = tid / 16;  // quad: pixels (2 qy + {0, 1}, 2 qx + {0, 1}) of the tile
  float acc[16][4];
#pragma unroll
  for (int o = 0; o < 16; ++o)
#pragma unroll
    for (int p = 0; p < 4; ++p) acc[o][p] = 0.f;

#pragma unroll 1
  for (int c0 = 0; c0 < 16; c0 += CP) {
    __syncthreads();
    // block1.conv1 + bn1 + SELU, channels c0 .. c0 + CP - 1, on the tile and its 1-pixel halo
    for (int i = tid; i < AH * AW; i += 128) {
      const int r = i / AW, col = i % AW;
      const int py = y0 - 1 + r, px = x0 - 1 + col;
      float a[CP];
#pragma unroll
      for (int o = 0; o < CP; ++o) a[o] = 0.f;
      if (py >= 0 && py < hp && px >= 0 && px < wp) {  // else conv2's zero padding
#pragma unroll
        for (int ci = 0; ci < 3; ++ci)
#pragma unroll
          for (int ky = 0; ky < 3; ++ky)
#pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
              const float v = img[ci][r + ky][col + kx];
#pragma unroll
              for (int o4 = 0; o4 < CP; o4 += 4) {
                const float4 u = *reinterpret_cast<const float4*>(&wsm[P_W1 + (ci * 9 + ky * 3 + kx) * 16 + c0 + o4]);
                a[o4 + 0] = fmaf(v, u.x, a[o4 + 0]);
                a[o4 + 1] = fmaf(v, u.y, a[o4 + 1]);
                a[o4 + 2] = fmaf(v, u.z, a[o4 + 2]);
                a[o4 + 3] = fmaf(v, u.w, a[o4 + 3]);
              }
            }
#pragma unroll
        for (int o = 0; o < CP; ++o) a[o] = selu(fmaf(a[o], wsm[P_S1 + c0 + o], wsm[P_T1 + c0 + o]));
      }
#pragma unroll
      for (int o = 0; o < CP; ++o) act[o][r][col] = a[o];
    }
    __syncthreads();
    // block1.conv2, the CP input channels of this pass
#pragma unroll 1
    for (int ci = 0; ci < CP; ++ci) {
      float win[4][4];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const float2 u = *reinterpret_cast<const float2*>(&act[ci][2 * qy + r][2 * qx]);
        const float2 v = *reinterpret_cast<const float2*>(&act[ci][2 * qy + r][2 * qx + 2]);
        win[r][0] = u.x;
        win[r][1] = u.y;
        win[r][2] = v.x;
        win[r][3] = v.y;
      }
      const float* wt = &wsm[P_W2 + (c0 + ci) * 144];
#pragma unroll
      for (int ky = 0; ky < 3; ++ky)
#pragma unroll
        for (int kx = 0; kx < 3; ++kx)
#pragma unroll
          for (int o4 = 0; o4 < 4; ++o4) {
            const float4 wv = *reinterpret_cast<const float4*>(&wt[(ky * 3 + kx) * 16 + o4 * 4]);
            const float ws[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const int o = o4 * 4 + j;
              acc[o][0] = fmaf(win[ky][kx], ws[j], acc[o][0]);
              acc[o][1] = fmaf(win[ky][kx + 1], ws[j], acc[o][1]);
              acc[o][2] = fmaf(win[ky + 1][kx], ws[j], acc[o][2]);
              acc[o][3] = fmaf(win[ky + 1][kx + 1], ws[j], acc[o][3]);
            }
          }
    }
  }

  // x1 = SELU(bn2(conv2)); the 2x2 average pool in avg_pool2d's order; the first level's score-head term
#pragma unroll
  for (int o = 0; o < 16; ++o)
#pragma unroll
    for (int p = 0; p < 4; ++p) acc[o][p] = selu(fmaf(acc[o][p], wsm[P_S2 + o], wsm[P_T2 + o]));
  const int Y = y0 + 2 * qy, X = x0 + 2 * qx;
  const int hp2 = hp / 2, wp2 = wp / 2;
  if constexpr (kFine) {
    uint32_t pv[8];
#pragma unroll
    for (int o = 0; o < 8; ++o) {
      const __half2 v = __floats2half2_rn((((acc[2 * o][0] + acc[2 * o][1]) + acc[2 * o][2]) + acc[2 * o][3]) / 4.f,
                                          (((acc[2 * o + 1][0] + acc[2 * o + 1][1]) + acc[2 * o + 1][2]) +
                                           acc[2 * o + 1][3]) / 4.f);
      pv[o] = *reinterpret_cast<const uint32_t*>(&v);
    }
    uint4* __restrict__ pl =
        reinterpret_cast<uint4*>(pooled_h + ((static_cast<size_t>(b) * hp2 + Y / 2) * wp2 + X / 2) * 16);
    pl[0] = make_uint4(pv[0], pv[1], pv[2], pv[3]);
    pl[1] = make_uint4(pv[4], pv[5], pv[6], pv[7]);
  } else {
    float* __restrict__ pl =
        pooled + static_cast<size_t>(b) * 16 * hp2 * wp2 + static_cast<size_t>(Y / 2) * wp2 + X / 2;
#pragma unroll
    for (int o = 0; o < 16; ++o)
      pl[static_cast<size_t>(o) * hp2 * wp2] = (((acc[o][0] + acc[o][1]) + acc[o][2]) + acc[o][3]) / 4.f;
  }

  float s[8][4];
#pragma unroll
  for (int k = 0; k < 8; ++k)
#pragma unroll
    for (int p = 0; p < 4; ++p) s[k][p] = 0.f;
#pragma unroll 1
  for (int j0 = 0; j0 < 32; j0 += 8) {
    float even[4];      // kFine: the even channel of the pair being packed
    uint32_t hv[4][4];  // kFine: channels j0 .. j0 + 7 of the quad's pixels as float16 pairs
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) {
      const int j = j0 + jj;
      const float4* wl = reinterpret_cast<const float4*>(&wsm[P_WL + j * 16]);
      float l[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int c4 = 0; c4 < 4; ++c4) {
        const float4 wv = wl[c4];
        const float wc[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
          for (int p = 0; p < 4; ++p) l[p] = fmaf(wc[c], acc[c4 * 4 + c][p], l[p]);
      }
      const float4* wsj = reinterpret_cast<const float4*>(&wsm[P_WS + j * 8]);
      const float4 u = wsj[0], t = wsj[1];
      const float wk[8] = {u.x, u.y, u.z, u.w, t.x, t.y, t.z, t.w};
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float g = selu(l[p]);
        if constexpr (kFine) {
          if (jj % 2 == 0) {
            even[p] = g;
          } else {
            const __half2 v = __floats2half2_rn(even[p], g);
            hv[p][jj / 2] = *reinterpret_cast<const uint32_t*>(&v);
          }
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) s[k][p] = fmaf(wk[k], g, s[k][p]);
      }
    }
    if constexpr (kFine) {
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const size_t px = (static_cast<size_t>(b) * hp + Y + p / 2) * wp + X + p % 2;
        *reinterpret_cast<uint4*>(fine + px * 32 + j0) = make_uint4(hv[p][0], hv[p][1], hv[p][2], hv[p][3]);
      }
    }
  }
  float* __restrict__ so = score1 + static_cast<size_t>(b) * 8 * hp * wp + static_cast<size_t>(Y) * wp + X;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float* q = so + static_cast<size_t>(k) * hp * wp;
    *reinterpret_cast<float2*>(q) = make_float2(s[k][0], s[k][1]);
    *reinterpret_cast<float2*>(q + wp) = make_float2(s[k][2], s[k][3]);
  }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(128, 3) aliked_stem_f32(const float* __restrict__ image, int h, int w,
                                                                     int pad_top, int pad_left, int hp, int wp,
                                                                     const float* __restrict__ params,
                                                                     float* __restrict__ pooled,
                                                                     float* __restrict__ score1) {
  stem<false>(image, h, w, pad_top, pad_left, hp, wp, params, pooled, nullptr, score1, nullptr);
}

extern "C" __global__ void __launch_bounds__(128, 3) aliked_stem_fine_f32(
    const float* __restrict__ image, int h, int w, int pad_top, int pad_left, int hp, int wp,
    const float* __restrict__ params, __half* __restrict__ pooled, float* __restrict__ score1,
    __half* __restrict__ fine) {
  stem<true>(image, h, w, pad_top, pad_left, hp, wp, params, nullptr, pooled, score1, fine);
}

// score1 [B, 8, hp, wp] (aliked_stem_f32), t2 [B, 8, hp / 2, wp / 2], t3 [B, 8, hp / 8, wp / 8],
// t4 [B, 8, hp / 32, wp / 32]: the coarse levels' score_head[0] terms. out [B, 1, h, w]: the unpadded score map.
// grid (wp / 32, hp / 16, B), block 128.
extern "C" __global__ void __launch_bounds__(128, 4) aliked_score_f32(const float* __restrict__ score1,
                                                                      const float* __restrict__ t2,
                                                                      const float* __restrict__ t3,
                                                                      const float* __restrict__ t4, int hp, int wp,
                                                                      int h, int w, int pad_top, int pad_left,
                                                                      const float* __restrict__ params,
                                                                      float* __restrict__ out) {
  constexpr int NA = (CS * H0 * W0 > 4 * H2 * W2) ? CS * H0 * W0 : 4 * H2 * W2;
  constexpr int N1 = (H1 * W1 + 127) / 128;  // first-convolution outputs per thread
  __shared__ __align__(16) float wsm[Q_ALL];
  __shared__ float ra[NA];  // the SELU'd input of one pass [CS][H0][W0]; later the second conv's output [4][H2][W2]
  __shared__ float s1[4][H1][W1];
  float(*s0)[H0][W0] = reinterpret_cast<float(*)[H0][W0]>(ra);
  float(*s2)[H2][W2] = reinterpret_cast<float(*)[H2][W2]>(ra);
  const int tid = threadIdx.x;
  const int b = blockIdx.z;
  const int y0 = blockIdx.y * SH, x0 = blockIdx.x * SW;
  for (int i = tid; i < Q_ALL; i += 128) wsm[i] = params[i];

  const size_t plane = static_cast<size_t>(hp) * wp;
  const int h2 = hp / 2, w2 = wp / 2, h8 = hp / 8, w8 = wp / 8, h32 = hp / 32, w32 = wp / 32;
  const float* __restrict__ a1 = score1 + static_cast<size_t>(b) * 8 * plane;
  const float* __restrict__ a2 = t2 + static_cast<size_t>(b) * 8 * h2 * w2;
  const float* __restrict__ a3 = t3 + static_cast<size_t>(b) * 8 * h8 * w8;
  const float* __restrict__ a4 = t4 + static_cast<size_t>(b) * 8 * h32 * w32;
  float acc[N1][4];
#pragma unroll
  for (int j = 0; j < N1; ++j)
#pragma unroll
    for (int o = 0; o < 4; ++o) acc[j][o] = 0.f;

#pragma unroll 1
  for (int k0 = 0; k0 < 8; k0 += CS) {
    __syncthreads();  // the previous pass's reads of s0 (and the weights' first use)
    for (int i = tid; i < H0 * W0; i += 128) {
      const int r = i / W0, col = i % W0;
      const int py = y0 - 3 + r, px = x0 - 3 + col;
      if (py >= 0 && py < hp && px >= 0 && px < wp) {
        const Axis y2 = axis(py, h2, hp), x2 = axis(px, w2, wp);
        const Axis y8 = axis(py, h8, hp), x8 = axis(px, w8, wp);
        const Axis y32 = axis(py, h32, hp), x32 = axis(px, w32, wp);
#pragma unroll
        for (int c = 0; c < CS; ++c) {
          const int k = k0 + c;
          float v = a1[k * plane + static_cast<size_t>(py) * wp + px];
          v = v + bilinear(a2 + static_cast<size_t>(k) * h2 * w2, w2, y2, x2);
          v = v + bilinear(a3 + static_cast<size_t>(k) * h8 * w8, w8, y8, x8);
          v = v + bilinear(a4 + static_cast<size_t>(k) * h32 * w32, w32, y32, x32);
          s0[c][r][col] = selu(v);
        }
      } else {
#pragma unroll
        for (int c = 0; c < CS; ++c) s0[c][r][col] = 0.f;
      }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < N1; ++j) {
      const int i = tid + 128 * j;
      if (i < H1 * W1) {
        const int r = i / W1, col = i % W1;
#pragma unroll
        for (int c = 0; c < CS; ++c)
#pragma unroll
          for (int ky = 0; ky < 3; ++ky)
#pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
              const float v = s0[c][r + ky][col + kx];
              const float4 wv = *reinterpret_cast<const float4*>(&wsm[Q_C1 + ((k0 + c) * 9 + ky * 3 + kx) * 4]);
              acc[j][0] = fmaf(v, wv.x, acc[j][0]);
              acc[j][1] = fmaf(v, wv.y, acc[j][1]);
              acc[j][2] = fmaf(v, wv.z, acc[j][2]);
              acc[j][3] = fmaf(v, wv.w, acc[j][3]);
            }
      }
    }
  }
#pragma unroll
  for (int j = 0; j < N1; ++j) {
    const int i = tid + 128 * j;
    if (i < H1 * W1) {
      const int r = i / W1, col = i % W1;
      const int py = y0 - 2 + r, px = x0 - 2 + col;
      const bool in = py >= 0 && py < hp && px >= 0 && px < wp;
#pragma unroll
      for (int o = 0; o < 4; ++o) s1[o][r][col] = in ? selu(acc[j][o]) : 0.f;
    }
  }
  __syncthreads();  // s1 complete; every read of s0 done (s2 reuses it)
  for (int i = tid; i < H2 * W2; i += 128) {
    const int r = i / W2, col = i % W2;
    const int py = y0 - 1 + r, px = x0 - 1 + col;
    float a[4] = {0.f, 0.f, 0.f, 0.f};
    if (py >= 0 && py < hp && px >= 0 && px < wp) {
#pragma unroll
      for (int ci = 0; ci < 4; ++ci)
#pragma unroll
        for (int ky = 0; ky < 3; ++ky)
#pragma unroll
          for (int kx = 0; kx < 3; ++kx) {
            const float v = s1[ci][r + ky][col + kx];
            const float4 wv = *reinterpret_cast<const float4*>(&wsm[Q_C2 + (ci * 9 + ky * 3 + kx) * 4]);
            a[0] = fmaf(v, wv.x, a[0]);
            a[1] = fmaf(v, wv.y, a[1]);
            a[2] = fmaf(v, wv.z, a[2]);
            a[3] = fmaf(v, wv.w, a[3]);
          }
#pragma unroll
      for (int o = 0; o < 4; ++o) a[o] = selu(a[o]);
    }
#pragma unroll
    for (int o = 0; o < 4; ++o) s2[o][r][col] = a[o];
  }
  __syncthreads();
  float* __restrict__ o = out + static_cast<size_t>(b) * h * w;
  for (int i = tid; i < SH * SW; i += 128) {
    const int r = i / SW, col = i % SW;
    const int y = y0 + r - pad_top, x = x0 + col - pad_left;
    if (y < 0 || y >= h || x < 0 || x >= w) continue;
    float a = 0.f;
#pragma unroll
    for (int ci = 0; ci < 4; ++ci)
#pragma unroll
      for (int ky = 0; ky < 3; ++ky)
#pragma unroll
        for (int kx = 0; kx < 3; ++kx) a = fmaf(s2[ci][r + ky][col + kx], wsm[Q_C3 + ci * 9 + ky * 3 + kx], a);
    o[static_cast<size_t>(y) * w + x] = 1.f / (1.f + expf(-a));
  }
}

// ALIKED's `simple_nms(scores, 2)` (5 x 5 windows, two suppression rounds) in one kernel, bit for bit: it only compares
// and selects the input values. The max pools skip positions outside the map (PyTorch's -inf padding) and propagate
// NaN as PyTorch's max_pool2d does. Each stage reads its input 2 pixels around its region: a 32 x 32 output tile loads
// the scores 10 pixels around it and the regions shrink by 2 per stage.
namespace nms {

constexpr int R = 2;             // the radius: 5 x 5 windows
constexpr int NT = 32;           // output tile side
constexpr int NH = 5 * R;        // the scores' halo: max pool, dilation, max pool, dilation, max pool
constexpr int NL = NT + 2 * NH;  // 52: side of the loaded tile
constexpr int NTHREADS = 256;

__device__ __forceinline__ float maxnan(float m, float v) { return (v > m || isnan(v)) ? v : m; }

// f(y, x) for the region HALO pixels around the output tile, EXTRA more rows above and below it; flat over the
// threads (all lanes busy), the sizes compile-time constants (no integer divisions).
template <int HALO, int EXTRA, class F>
__device__ __forceinline__ void region(F f) {
  constexpr int lo = NH - HALO, n = NT + 2 * HALO, rows = n + 2 * EXTRA;
  for (int e = threadIdx.x; e < rows * n; e += NTHREADS) f(lo - EXTRA + e / n, lo + e % n);
}

// use(y, x, m): m = the 5 x 5 max of src around (y, x), on the region HALO pixels around the output tile (separable:
// the row maxima into tmp first). Ends with a barrier: use's writes are visible, tmp is free.
template <int HALO, class Src, class Use>
__device__ __forceinline__ void pool5(Src src, float (*tmp)[NL], Use use) {
  region<HALO, R>([&](int y, int x) {
    float m = src(y, x - R);
#pragma unroll
    for (int d = 1 - R; d <= R; ++d) m = maxnan(m, src(y, x + d));
    tmp[y][x] = m;
  });
  __syncthreads();
  region<HALO, 0>([&](int y, int x) {
    float m = tmp[y - R][x];
#pragma unroll
    for (int d = 1 - R; d <= R; ++d) m = maxnan(m, tmp[y + d][x]);
    use(y, x, m);
  });
  __syncthreads();
}

struct Tile {
  float sc[NL][NL];          // the scores, -inf outside the map
  float tmp[NL][NL];         // row maxima
  unsigned char mm[NL][NL];  // max_mask
  unsigned char sm[NL][NL];  // supp_mask of the current round
};

// One suppression round; HS: the supp_mask's halo (6, then 2).
template <int HS, class Inside>
__device__ __forceinline__ void suppress(Tile& t, Inside inside) {
  // supp_mask = max_pool(max_mask) > 0
  pool5<HS>([&](int y, int x) { return static_cast<float>(t.mm[y][x]); }, t.tmp,
            [&](int y, int x, float m) { t.sm[y][x] = m > 0.f; });
  // max_mask |= (supp_scores == max_pool(supp_scores)) & ~supp_mask
  auto supp = [&](int y, int x) { return inside(y, x) ? (t.sm[y][x] ? 0.f : t.sc[y][x]) : -INFINITY; };
  pool5<HS - R>(supp, t.tmp, [&](int y, int x, float m) {
    if (inside(y, x) && !t.sm[y][x] && supp(y, x) == m) t.mm[y][x] = 1;
  });
}

}  // namespace nms

// scores, out: [B, 1, h, w] float32 contiguous. grid (ceil(w / 32), ceil(h / 32), B), block 256.
extern "C" __global__ void __launch_bounds__(nms::NTHREADS) aliked_nms_f32(const float* __restrict__ scores, int h,
                                                                           int w, float* __restrict__ out) {
  using namespace nms;
  __shared__ Tile t;
  const int y0 = blockIdx.y * NT - NH, x0 = blockIdx.x * NT - NH;
  const size_t plane = static_cast<size_t>(h) * w;
  const float* __restrict__ s = scores + blockIdx.z * plane;
  auto inside = [&](int y, int x) { return y0 + y >= 0 && y0 + y < h && x0 + x >= 0 && x0 + x < w; };
  region<NH, 0>([&](int y, int x) {
    t.sc[y][x] = inside(y, x) ? s[static_cast<size_t>(y0 + y) * w + x0 + x] : -INFINITY;
  });
  __syncthreads();
  // max_mask = scores == max_pool(scores)
  pool5<NH - R>([&](int y, int x) { return t.sc[y][x]; }, t.tmp,
                [&](int y, int x, float m) { t.mm[y][x] = inside(y, x) && t.sc[y][x] == m; });
  suppress<NH - 2 * R>(t, inside);
  suppress<NH - 4 * R>(t, inside);
  float* __restrict__ o = out + blockIdx.z * plane;
  region<0, 0>([&](int y, int x) {
    if (inside(y, x)) o[static_cast<size_t>(y0 + y) * w + x0 + x] = t.mm[y][x] ? t.sc[y][x] : 0.f;
  });
}
