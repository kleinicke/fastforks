// ALIKED-n16's full-resolution stem and score head (fastforks; FlexGlue's and LightGlue's keypoint detector).
//
// aliked_stem_f32: block1 (3x3 conv 3->16, BatchNorm, SELU, 3x3 conv 16->16, BatchNorm, SELU) of the replicate-padded
//   image, its 2x2 average pool (block2's input) and the first level's score-head term
//   score_head[0][:, :32] . SELU(conv1(x1)) (8 channels). One 128-thread block per 16 x 32 tile; each thread owns a
//   2 x 2 pixel quad. The first convolution runs in four passes of 4 channels over the tile plus a 1-pixel halo, the
//   second accumulates the passes' input channels in registers in order (the FMA order of one pass over 16 channels).
//   The passes keep the shared memory small: 3 blocks per SM instead of 2.
// aliked_stem_fine_f16: the same outputs for the float16 ALIKED with descriptors (LightGlue), on tensor cores in the
//   autocast network's precision (float16 operands, float32 accumulation; see namespace fine): the pool in float16
//   channels last (block2's input), the first level SELU(conv1(x1)) in float16 channels last (the descriptors read it)
//   and the first level's float32 score-head term.
// aliked_block2_f16: the float16 ALIKED's block2 on the pool (3x3 conv 16->32, BatchNorm, SELU, 3x3 conv 32->32,
//   BatchNorm, plus the 1x1 downsample, SELU), the second level SELU(conv2(x2)) and block3's input, the 4x4 average
//   pool of x2, on tensor cores in the same precision (see namespace b2). One 128-thread block per 16 x 16 tile.
// aliked_score_f32: the score-head input (first level + the coarse levels' 8-channel terms upsampled bilinearly,
//   align_corners), SELU, three 3x3 convolutions (8->4->4->1) with SELU, sigmoid; writes the unpadded score map. A
//   256-thread block walks down a strip of 58 columns, 96 rows, two rows per step (see namespace score).
// aliked_nms_f32: ALIKED's simple_nms of the score map (radius 2) in one pass per 32 x 32 tile, bit for bit.
//
// aliked_stem_f32 and aliked_score_f32: plain float32 FMA arithmetic. The zero padding of every convolution sits at the
// padded image's border.
#include <cuda_fp16.h>

#include <cstdint>

namespace {

constexpr float kSeluScale = 1.0507009873554805f;
constexpr float kSeluNeg = 1.6732632423543772f * 1.0507009873554805f;  // PyTorch's float alpha * scale

// expm1f(x) for x <= 0, bit for bit (checked for every float x <= 0, results/raw/2026-12-21_aliked_stemfine/
// expm1_exh.cu): CUDA 12.8's expm1f arithmetic (j = rint(x log2 e) unless |x| < 0.41, f = x - j ln 2 in two steps, a
// degree-5 polynomial, 2^j (f p + f + 1) - 1) without the cases only x > 0 reaches (j = 128, overflow), -1 below
// j = -25, and 2^j from its exponent bits instead of ex2.approx.
__device__ __forceinline__ float expm1_neg(float x) {
  const float r = rintf(x * __int_as_float(0x3FB8AA3B));
  const float j = fabsf(x) < __int_as_float(0x3ED1EB85) ? 0.f : r;
  const float f = fmaf(j, __int_as_float(0xB5BFBE8E), fmaf(j, __int_as_float(0xBF317200), x));
  float p = fmaf(f, __int_as_float(0x3AB5EBE6), __int_as_float(0x3C095663));
  p = fmaf(p, f, __int_as_float(0x3D2AABE3));
  p = fmaf(p, f, __int_as_float(0x3E2AA9F6));
  p = fmaf(p, f, __int_as_float(0x3EFFFFFE));
  p = fmaf(f * p, f, f);
  const bool tiny = j < -25.f;  // also -inf
  // 2^j for j in [-25, 0]: j + 127 sits in the low mantissa bits of j + 1.5 * 2^23 + 127
  const float e = __int_as_float(__float_as_int((tiny ? 0.f : j) + 12583039.f) << 23);
  const float y = fmaf(p, e, e - 1.f);
  return x == 0.f ? x + x : (tiny ? -1.f : y);
}

// SELU as x <= 0 ? expm1f(x) * alpha * scale : x * scale, bit for bit; branch-free (expm1_neg of min(x, 0) always):
// a warp's inputs mix signs
__device__ __forceinline__ float selu(float x) {
  const float e = expm1_neg(x <= 0.f ? x : 0.f) * kSeluNeg;
  return x <= 0.f ? e : x * kSeluScale;
}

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
constexpr int Q_C1 = 0;                  // [8][9][4]: score_head[2] [ci][tap][oc]
constexpr int Q_C2 = Q_C1 + 8 * 9 * 4;   // [4][9][4]: score_head[4]
constexpr int Q_C3 = Q_C2 + 4 * 9 * 4;   // [4][9]: score_head[6]
constexpr int Q_ALL = Q_C3 + 4 * 9;      // 468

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
// (pad_top, pad_left), replicate padding. score1 [B, 8, hp, wp]; pooled [B, 16, hp / 2, wp / 2].
// grid (wp / 32, hp / 16, B), block 128.
__device__ __forceinline__ void stem(const float* __restrict__ image, int h, int w, int pad_top, int pad_left, int hp,
                                     int wp, const float* __restrict__ params, float* __restrict__ pooled,
                                     float* __restrict__ score1) {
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
  float* __restrict__ pl = pooled + static_cast<size_t>(b) * 16 * hp2 * wp2 + static_cast<size_t>(Y / 2) * wp2 + X / 2;
#pragma unroll
  for (int o = 0; o < 16; ++o)
    pl[static_cast<size_t>(o) * hp2 * wp2] = (((acc[o][0] + acc[o][1]) + acc[o][2]) + acc[o][3]) / 4.f;

  float s[8][4];
#pragma unroll
  for (int k = 0; k < 8; ++k)
#pragma unroll
    for (int p = 0; p < 4; ++p) s[k][p] = 0.f;
#pragma unroll 1
  for (int j0 = 0; j0 < 32; j0 += 8) {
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
#pragma unroll
        for (int k = 0; k < 8; ++k) s[k][p] = fmaf(wk[k], g, s[k][p]);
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
  stem(image, h, w, pad_top, pad_left, hp, wp, params, pooled, score1);
}

// ---- aliked_stem_fine_f16 --------------------------------------------------------------------------------------
// block1, the pool, the first level and its score-head term on tensor cores (mma.sync m16n8k16, float16 operands,
// float32 accumulation). The operands are rounded to float16 where the autocast network rounds its activations: the
// image, conv1's and conv2's SELU outputs, the projection's SELU output and all weights. BatchNorm, SELU and the pool
// run in float32 on the accumulators, so each activation is rounded once (autocast also rounds after each convolution
// and BatchNorm). A 128-thread block owns a 16 x 32 tile:
//   conv1 3 -> 16: im2col A fragments straight from a channels-last float16 image tile of 4 channels (the fourth is
//     zero; k = tap * 4 + ci, 36 padded to 48, one 32-bit load per fragment register), on the tile and its 1-pixel
//     halo (18 x 34 positions = 39 m-tiles over the 4 warps); BN + SELU -> act (float16 channels last, swizzled)
//   conv2 16 -> 16: each warp owns 4 rows, two at a time (4 m-tiles: 2 rows x 2 column halves); 9 taps x one k16
//     step, A by ldmatrix from act; BN + SELU -> x1 (float32 fragments)
//   pool: x1's 2 x 2 average in avg_pool2d's order (rows in registers, columns by one shuffle) -> pooled (float16)
//   projection 16 -> 32: A = x1 as float16 (an accumulator fragment has the layout of the next MMA's A fragment);
//     SELU -> fine (float16 channels last), staged in the dead image tile for coalesced 16-byte stores
//   score term 32 -> 8: A = the projection's SELU outputs as float16 -> score1 (float32)
namespace fine {
constexpr int NA = AH * AW;           // 612 conv1 positions
constexpr int MT1 = (NA + 15) / 16;   // 39 conv1 m-tiles
// B fragments in shared memory, per lane: uint2 {b0, b1} of a (k16 x n8) tile
constexpr int B1 = 0;                 // conv1: [k16 step 3][n tile 2], k = tap * 4 + ci
constexpr int B2 = B1 + 6;            // conv2: [tap 9][n tile 2], k = ci
constexpr int BL = B2 + 18;           // projection: [n tile 4], k = c
constexpr int BS = BL + 4;            // score term: [k16 step 2], n = k
constexpr int NB = BS + 2;            // 30 tiles

// SELU with 2^(x log2 e) from ex2.approx. Against PyTorch's float SELU on every float x <= 0
// (results/raw/2026-12-21_aliked_stemtc/aselu_exh.cu): absolute error at most 2.4e-7, far below the float16 step of
// outputs above 1e-3; for x = -6 i / 2^28 0.01 % of the float16 roundings differ, by one step. NaN stays NaN.
__device__ __forceinline__ float selu_ex2(float x) {
  float e;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(fminf(x, 0.f) * 1.4426950408889634f));
  return x <= 0.f ? fmaf(e, kSeluNeg, -kSeluNeg) : x * kSeluScale;
}
__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
  const __half2 v = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint2 b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(static_cast<unsigned>(__cvta_generic_to_shared(p))));
}
// act: 16 float16 channels per position, the two 8-channel halves swapped every 4 positions (an ldmatrix's 8
// consecutive positions hit 8 different 16-byte bank groups)
__device__ __forceinline__ int aoff(int p, int half) { return p * 16 + ((half ^ ((p >> 2) & 1)) << 3); }
}  // namespace fine

// image [B, 3, h, w] (unpadded, contiguous); the padded image is hp x wp (multiples of 32) with the original at
// (pad_top, pad_left), replicate padding. pooled [B, hp / 2, wp / 2, 16] and fine [B, hp, wp, 32] float16 (channels
// last), score1 [B, 8, hp, wp] float32. grid (wp / 32, hp / 16, B), block 128.
extern "C" __global__ void __launch_bounds__(128, 3) aliked_stem_fine_f16(
    const float* __restrict__ image, int h, int w, int pad_top, int pad_left, int hp, int wp,
    const float* __restrict__ params, __half* __restrict__ pooled, float* __restrict__ score1,
    __half* __restrict__ fine) {
  using namespace fine;
  __shared__ __align__(16) uint32_t img[IH * IW * 2];  // [row][col] x 4 float16 channels; later the fine staging
  __shared__ __align__(16) __half act[NA * 16];
  __shared__ uint2 bsm[NB][32];
  static_assert(sizeof(img) >= 4 * 1024, "the fine staging (1 KB per warp) reuses the image tile");
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, g = lane / 4, t = lane % 4;
  const int b = blockIdx.z;
  const int y0 = blockIdx.y * TH, x0 = blockIdx.x * TW;

  const float* __restrict__ im = image + static_cast<size_t>(b) * 3 * h * w;
  for (int i = tid; i < IH * IW; i += 128) {
    const int py = y0 - 2 + i / IW, px = x0 - 2 + i % IW;
    float v[3] = {0.f, 0.f, 0.f};  // block1.conv1's zero padding outside the padded image
    if (py >= 0 && py < hp && px >= 0 && px < wp) {
      const int sy = min(max(py - pad_top, 0), h - 1), sx = min(max(px - pad_left, 0), w - 1);
#pragma unroll
      for (int c = 0; c < 3; ++c) v[c] = im[(static_cast<size_t>(c) * h + sy) * w + sx];
    }
    *reinterpret_cast<uint2*>(&img[2 * i]) = make_uint2(pack2(v[0], v[1]), pack2(v[2], 0.f));
  }
  // B fragments: lane (g, t) holds B[2t, 2t + 1][g] and B[2t + 8, 2t + 9][g] of each (k16 x n8) tile
  for (int i = tid; i < NB * 32; i += 128) {
    const int tile = i / 32, l = i % 32, n = l / 4, k0 = 2 * (l % 4);
    float v[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int kk = k0 + (e & 1) + (e >> 1) * 8;
      if (tile < B2) {  // conv1: k = tap * 4 + ci
        const int k = (tile / 2) * 16 + kk, oc = (tile % 2) * 8 + n;
        v[e] = k % 4 < 3 && k / 4 < 9 ? params[P_W1 + (k % 4 * 9 + k / 4) * 16 + oc] : 0.f;
      } else if (tile < BL) {  // conv2
        const int tap = (tile - B2) / 2, oc = ((tile - B2) % 2) * 8 + n;
        v[e] = params[P_W2 + kk * 144 + tap * 16 + oc];
      } else if (tile < BS) {  // projection: n = j
        v[e] = params[P_WL + ((tile - BL) * 8 + n) * 16 + kk];
      } else {  // score term: k = j
        v[e] = params[P_WS + ((tile - BS) * 16 + kk) * 8 + n];
      }
    }
    bsm[tile][l] = make_uint2(pack2(v[0], v[1]), pack2(v[2], v[3]));
  }
  // this lane's image word offsets: taps 4 s + 2 hi + t / 2 for s < 2 (j = 2 s + hi), tap 8 (j = 4), channel pair t % 2
  int tofs[5];
#pragma unroll
  for (int j = 0; j < 5; ++j) {
    const int tap = min(2 * j + t / 2, 8);
    tofs[j] = ((tap / 3) * IW + tap % 3) * 2 + t % 2;
  }
  float s1[2][2], t1[2][2];  // bn1 of this lane's channels nt * 8 + 2t + e
#pragma unroll
  for (int nt = 0; nt < 2; ++nt)
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      s1[nt][e] = params[P_S1 + nt * 8 + 2 * t + e];
      t1[nt][e] = params[P_T1 + nt * 8 + 2 * t + e];
    }
  __syncthreads();

  // conv1 + bn1 + SELU on the 612 positions (m-tiles of 16 positions in row-major order) -> act
#pragma unroll 1
  for (int mt = warp; mt < MT1; mt += 4) {
    int base[2];
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int p = min(mt * 16 + g + 8 * rr, NA - 1);
      base[rr] = 2 * ((p / AW) * IW + p % AW);
    }
    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int s = 0; s < 3; ++s) {
      uint32_t a[4];  // a0: (row g, taps 4 s + t / 2) a1: (row g + 8, same) a2, a3: taps 4 s + 2 + t / 2
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int rr = q & 1, hi = q >> 1;
        if (s < 2) a[q] = img[base[rr] + tofs[2 * s + hi]];
        else a[q] = hi || t >= 2 ? 0u : img[base[rr] + tofs[4]];  // taps 9..11: zero
      }
      mma(acc[0], a, bsm[B1 + s * 2][lane]);
      mma(acc[1], a, bsm[B1 + s * 2 + 1][lane]);
    }
#pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
      const int p = mt * 16 + g + 8 * rr;
      if (p < NA) {
        const int py = y0 - 1 + p / AW, px = x0 - 1 + p % AW;
        const bool in = py >= 0 && py < hp && px >= 0 && px < wp;  // else conv2's zero padding
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const float v0 = in ? selu_ex2(fmaf(acc[nt][2 * rr], s1[nt][0], t1[nt][0])) : 0.f;
          const float v1 = in ? selu_ex2(fmaf(acc[nt][2 * rr + 1], s1[nt][1], t1[nt][1])) : 0.f;
          *reinterpret_cast<uint32_t*>(&act[aoff(p, nt) + 2 * t]) = pack2(v0, v1);
        }
      }
    }
  }
  float s2[2][2], t2[2][2];  // bn2 of this lane's channels
#pragma unroll
  for (int nt = 0; nt < 2; ++nt)
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      s2[nt][e] = params[P_S2 + nt * 8 + 2 * t + e];
      t2[nt][e] = params[P_T2 + nt * 8 + 2 * t + e];
    }
  __syncthreads();

  const int hp2 = hp / 2, wp2 = wp / 2;
  char* const stage = reinterpret_cast<char*>(img) + warp * 1024;  // pixel q, 16-byte chunk c at q * 64 + (c ^ q / 2 % 4) * 16
#pragma unroll 1
  for (int q = 0; q < 2; ++q) {
    const int y = 4 * warp + 2 * q;  // tile rows y, y + 1
    float acc[2][2][2][4];           // [dy][xh][nt][c]
#pragma unroll
    for (int dy = 0; dy < 2; ++dy)
#pragma unroll
      for (int xh = 0; xh < 2; ++xh)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[dy][xh][nt][c] = 0.f;
#pragma unroll
    for (int tap = 0; tap < 9; ++tap) {
      const int ky = tap / 3, kx = tap % 3;
      const uint2 bw0 = bsm[B2 + tap * 2][lane], bw1 = bsm[B2 + tap * 2 + 1][lane];
#pragma unroll
      for (int dy = 0; dy < 2; ++dy)
#pragma unroll
        for (int xh = 0; xh < 2; ++xh) {
          uint32_t a[4];
          ldsm4(a, &act[aoff((y + dy + ky) * AW + xh * 16 + lane % 16 + kx, lane / 16)]);
          mma(acc[dy][xh][0], a, bw0);
          mma(acc[dy][xh][1], a, bw1);
        }
    }
    // x1 = SELU(bn2(conv2)), float32
#pragma unroll
    for (int dy = 0; dy < 2; ++dy)
#pragma unroll
      for (int xh = 0; xh < 2; ++xh)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[dy][xh][nt][c] = selu_ex2(fmaf(acc[dy][xh][nt][c], s2[nt][c & 1], t2[nt][c & 1]));
    // the 2 x 2 pool, ((x00 + x01) + x10) + x11: columns x, x + 1 are lanes g, g ^ 1 (lane ^ 4)
#pragma unroll
    for (int xh = 0; xh < 2; ++xh)
#pragma unroll
      for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {  // pixel g or g + 8 of the m-tile
          float pv[2];
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const float a00 = acc[0][xh][nt][2 * rr + e], a10 = acc[1][xh][nt][2 * rr + e];
            const float a01 = __shfl_xor_sync(0xffffffffu, a00, 4), a11 = __shfl_xor_sync(0xffffffffu, a10, 4);
            pv[e] = (((a00 + a01) + a10) + a11) / 4.f;
          }
          if (g % 2 == 0) {
            const int X = x0 + xh * 16 + g + 8 * rr, Y = y0 + y;
            *reinterpret_cast<uint32_t*>(pooled + ((static_cast<size_t>(b) * hp2 + Y / 2) * wp2 + X / 2) * 16 + nt * 8 + 2 * t) =
                pack2(pv[0], pv[1]);
          }
        }
    // projection (1 x 1, 16 -> 32) + SELU -> fine; score term (32 -> 8) -> score1
#pragma unroll
    for (int dy = 0; dy < 2; ++dy)
#pragma unroll
      for (int xh = 0; xh < 2; ++xh) {
        const float(&x1)[2][4] = acc[dy][xh];
        const uint32_t a[4] = {pack2(x1[0][0], x1[0][1]), pack2(x1[0][2], x1[0][3]), pack2(x1[1][0], x1[1][1]),
                               pack2(x1[1][2], x1[1][3])};
        uint32_t gh[4][2];  // SELU(projection) as float16 pairs: [n tile][pixel g / g + 8]
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          float l[4] = {0.f, 0.f, 0.f, 0.f};
          mma(l, a, bsm[BL + nt][lane]);
          gh[nt][0] = pack2(selu_ex2(l[0]), selu_ex2(l[1]));
          gh[nt][1] = pack2(selu_ex2(l[2]), selu_ex2(l[3]));
        }
        const int Y = y0 + y + dy;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
          for (int rr = 0; rr < 2; ++rr) {
            const int px = g + 8 * rr;
            *reinterpret_cast<uint32_t*>(stage + px * 64 + ((nt ^ (px / 2 % 4)) * 16) + 4 * t) = gh[nt][rr];
          }
        __syncwarp();
        __half* f0 = fine + ((static_cast<size_t>(b) * hp + Y) * wp + x0 + xh * 16) * 32;
#pragma unroll
        for (int i = 0; i < 2; ++i) {  // 8 pixels x 64 bytes per store
          const int px = lane / 4 + 8 * i, c = lane % 4;
          *reinterpret_cast<uint4*>(f0 + px * 32 + c * 8) =
              *reinterpret_cast<const uint4*>(stage + px * 64 + ((c ^ (px / 2 % 4)) * 16));
        }
        __syncwarp();
        float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kc = 0; kc < 2; ++kc) {
          const uint32_t a2[4] = {gh[2 * kc][0], gh[2 * kc][1], gh[2 * kc + 1][0], gh[2 * kc + 1][1]};
          mma(s, a2, bsm[BS + kc][lane]);
        }
        float* so = score1 + static_cast<size_t>(b) * 8 * hp * wp + static_cast<size_t>(Y) * wp + x0 + xh * 16 + g;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          so[static_cast<size_t>(2 * t + e) * hp * wp] = s[e];
          so[static_cast<size_t>(2 * t + e) * hp * wp + 8] = s[2 + e];
        }
      }
  }
}

// aliked_block2_f16: implicit GEMMs on mma.sync (float16 operands, float32 accumulation), k16 steps of B fragments
// read per lane from params (L1). conv1 + bn1 + SELU run on the 18 x 18 positions of the tile plus a 1-pixel halo
// (21 m-tiles of 16 positions in row-major order, k = the 16 input channels of one tap) and write float16 to shared
// memory, zero outside the image (conv2's padding). Each warp then owns 4 tile rows: conv2 (k = 16 channels of one
// tap), times bn2's scale in float32, then the downsample (k = the input pixel's 16 channels) accumulates on top;
// + shift (bn2's and the downsample bias), SELU gives x2 in float32. Every weight is rounded to float16 as autocast
// rounds it; the activations are rounded fewer times. The 4x4 pool sums the warp's 4 rows and 4 columns of x2; the
// projection reads x2's C fragments as A fragments (float16, as autocast rounds x2).
namespace b2 {
constexpr int BH = 16, BW = 16, WARPS = BH / 4;  // output tile: 4 rows per warp, one m-tile of 16 pixels per row
constexpr int MH = BH + 2, MW = BW + 2;          // conv1 output (conv2 input) tile
constexpr int BIH = BH + 4, BIW = BW + 4;          // input tile
constexpr int NM = MH * MW;                      // 324 conv1 positions
constexpr int MT = (NM + 15) / 16;               // 21 conv1 m-tiles
constexpr int MC = 6;                            // conv1 m-tiles per warp pass (m0, m0 + WARPS, ...): one pass
// B fragments in params, uint2 per lane of each (k16 x n8) tile
constexpr int F1 = 0;        // conv1: [tap 9][n tile 4], k = ci
constexpr int F2 = F1 + 36;  // conv2: [tap 9][k half 2][n tile 4], k = ci % 16
constexpr int FD = F2 + 72;  // downsample: [n tile 4], k = ci
constexpr int FP = FD + 4;   // projection: [k half 2][n tile 4]
constexpr int NF = FP + 8;   // 120 tiles, then float32 bn1 scale, bn1 shift, bn2 scale, x2 shift ([32] each)
// mid: 32 float16 channels per position, the 8-channel chunk c at (c ^ (p / 2) % 4): an ldmatrix's 8 consecutive
// positions hit 8 different 16-byte bank groups
__device__ __forceinline__ int moff(int p, int c) { return p * 32 + ((c ^ ((p >> 1) & 3)) << 3); }
}  // namespace b2

// x [B, hp2, wp2, 16] float16 (stem_fine's pool, channels last), hp2 and wp2 multiples of 16; level2
// [B, hp2, wp2, 32] and pool4 [B, hp2 / 4, wp2 / 4, 32] float16 channels last. grid (wp2 / 16, hp2 / 16, B),
// block 128.
extern "C" __global__ void __launch_bounds__(32 * b2::WARPS, 2) aliked_block2_f16(
    const __half* __restrict__ x, int hp2, int wp2, const uint32_t* __restrict__ params, __half* __restrict__ level2,
    __half* __restrict__ pool4) {
  using namespace fine;
  using namespace b2;
  __shared__ __align__(16) __half in[BIH * BIW * 16];  // input tile (aoff layout); later the level-2 staging
  __shared__ __align__(16) __half mid[NM * 32];
  static_assert(sizeof(in) >= WARPS * 1024, "the level-2 staging (1 KB per warp) reuses the input tile");
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, g = lane / 4, t = lane % 4;
  const int b = blockIdx.z, y0 = blockIdx.y * BH, x0 = blockIdx.x * BW;
  const uint2* __restrict__ frag = reinterpret_cast<const uint2*>(params);
  const float* __restrict__ vec = reinterpret_cast<const float*>(params + NF * 64);

  const __half* __restrict__ xb = x + static_cast<size_t>(b) * hp2 * wp2 * 16;
  for (int i = tid; i < BIH * BIW * 2; i += 32 * WARPS) {
    const int p = i / 2, c = i % 2, py = y0 - 2 + p / BIW, px = x0 - 2 + p % BIW;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);  // conv1's zero padding
    if (py >= 0 && py < hp2 && px >= 0 && px < wp2)
      v = __ldg(reinterpret_cast<const uint4*>(xb + (static_cast<size_t>(py) * wp2 + px) * 16) + c);
    *reinterpret_cast<uint4*>(&in[aoff(p, c)]) = v;
  }
  float s1[4][2], t1[4][2];  // bn1 of this lane's channels nt * 8 + 2t + e
#pragma unroll
  for (int nt = 0; nt < 4; ++nt)
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      s1[nt][e] = vec[nt * 8 + 2 * t + e];
      t1[nt][e] = vec[32 + nt * 8 + 2 * t + e];
    }
  __syncthreads();

  // conv1 + bn1 + SELU -> mid
#pragma unroll 1
  for (int m0 = warp; m0 < MT; m0 += WARPS * MC) {
    int base[MC];  // input position of this lane's ldmatrix row at tap (0, 0)
#pragma unroll
    for (int j = 0; j < MC; ++j) {
      const int p = min((m0 + j * WARPS) * 16 + lane % 16, NM - 1);
      base[j] = (p / MW) * BIW + p % MW;
    }
    float acc[MC][4][4];
#pragma unroll
    for (int j = 0; j < MC; ++j)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[j][nt][c] = 0.f;
#pragma unroll
    for (int tap = 0; tap < 9; ++tap) {
      const int d = (tap / 3) * BIW + tap % 3;
      uint2 bw[4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) bw[nt] = __ldg(&frag[(F1 + tap * 4 + nt) * 32 + lane]);
#pragma unroll
      for (int j = 0; j < MC; ++j)
        if (m0 + j * WARPS < MT) {
          uint32_t a[4];
          ldsm4(a, &in[aoff(base[j] + d, lane / 16)]);
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) mma(acc[j][nt], a, bw[nt]);
        }
    }
#pragma unroll
    for (int j = 0; j < MC; ++j)
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int p = (m0 + j * WARPS) * 16 + g + 8 * rr;
        if (p < NM) {
          const int py = y0 - 1 + p / MW, px = x0 - 1 + p % MW;
          const bool inside = py >= 0 && py < hp2 && px >= 0 && px < wp2;  // else conv2's zero padding
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const float v0 = inside ? selu_ex2(fmaf(acc[j][nt][2 * rr], s1[nt][0], t1[nt][0])) : 0.f;
            const float v1 = inside ? selu_ex2(fmaf(acc[j][nt][2 * rr + 1], s1[nt][1], t1[nt][1])) : 0.f;
            *reinterpret_cast<uint32_t*>(&mid[moff(p, nt) + 2 * t]) = pack2(v0, v1);
          }
        }
      }
  }
  __syncthreads();

  // conv2 + downsample: tile rows 4 warp + r, columns lane % 16 of the ldmatrix rows
  float acc[4][4][4];
#pragma unroll
  for (int r = 0; r < 4; ++r)
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[r][nt][c] = 0.f;
#pragma unroll
  for (int tap = 0; tap < 9; ++tap) {
    const int d = (tap / 3) * MW + tap % 3;
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      uint2 bw[4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) bw[nt] = __ldg(&frag[(F2 + (tap * 2 + kh) * 4 + nt) * 32 + lane]);
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        uint32_t a[4];
        ldsm4(a, &mid[moff((4 * warp + r) * MW + lane % 16 + d, 2 * kh + lane / 16)]);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) mma(acc[r][nt], a, bw[nt]);
      }
    }
  }
#pragma unroll
  for (int nt = 0; nt < 4; ++nt)
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const float sc = vec[64 + nt * 8 + 2 * t + e];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        acc[r][nt][e] *= sc;
        acc[r][nt][2 + e] *= sc;
      }
    }
  {
    uint2 bw[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) bw[nt] = __ldg(&frag[(FD + nt) * 32 + lane]);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      uint32_t a[4];
      ldsm4(a, &in[aoff((4 * warp + r + 2) * BIW + lane % 16 + 2, lane / 16)]);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) mma(acc[r][nt], a, bw[nt]);
    }
  }
  // x2 = SELU(acc + shift), float32
#pragma unroll
  for (int nt = 0; nt < 4; ++nt)
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const float sh = vec[96 + nt * 8 + 2 * t + e];
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        acc[r][nt][e] = selu_ex2(acc[r][nt][e] + sh);
        acc[r][nt][2 + e] = selu_ex2(acc[r][nt][2 + e] + sh);
      }
    }
  // block3's 4x4 average pool: the warp's 4 rows, then columns g .. g ^ 3 (lanes ^ 4, ^ 8)
  {
    float pv[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        float v = ((acc[0][nt][c] + acc[1][nt][c]) + acc[2][nt][c]) + acc[3][nt][c];
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        pv[nt][c] = v * 0.0625f;
      }
    if (g % 4 == 0) {
      const int wq = wp2 / 4;
      __half* q = pool4 + (static_cast<size_t>(b) * (hp2 / 4) + y0 / 4 + warp) * wq * 32;
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {  // pixel g (cells 0, 1) or g + 8 (cells 2, 3) of the row
        const int X = x0 / 4 + g / 4 + 2 * rr;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
          *reinterpret_cast<uint32_t*>(q + X * 32 + nt * 8 + 2 * t) = pack2(pv[nt][2 * rr], pv[nt][2 * rr + 1]);
      }
    }
  }
  __syncthreads();  // every warp's downsample has read the input tile
  // level 2 = SELU(projection(x2)), staged per warp for 16-byte stores
  char* const stage = reinterpret_cast<char*>(in) + warp * 1024;  // pixel q, chunk c at q * 64 + (c ^ q / 2 % 4) * 16
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const float(&x2)[4][4] = acc[r];
    const uint32_t a0[4] = {pack2(x2[0][0], x2[0][1]), pack2(x2[0][2], x2[0][3]), pack2(x2[1][0], x2[1][1]),
                            pack2(x2[1][2], x2[1][3])};
    const uint32_t a1[4] = {pack2(x2[2][0], x2[2][1]), pack2(x2[2][2], x2[2][3]), pack2(x2[3][0], x2[3][1]),
                            pack2(x2[3][2], x2[3][3])};
    uint32_t gh[4][2];  // [n tile][pixel g / g + 8]
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      float l[4] = {0.f, 0.f, 0.f, 0.f};
      mma(l, a0, __ldg(&frag[(FP + nt) * 32 + lane]));
      mma(l, a1, __ldg(&frag[(FP + 4 + nt) * 32 + lane]));
      gh[nt][0] = pack2(selu_ex2(l[0]), selu_ex2(l[1]));
      gh[nt][1] = pack2(selu_ex2(l[2]), selu_ex2(l[3]));
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const int px = g + 8 * rr;
        *reinterpret_cast<uint32_t*>(stage + px * 64 + ((nt ^ (px / 2 % 4)) * 16) + 4 * t) = gh[nt][rr];
      }
    __syncwarp();
    __half* f0 = level2 + ((static_cast<size_t>(b) * hp2 + y0 + 4 * warp + r) * wp2 + x0) * 32;
#pragma unroll
    for (int i = 0; i < 2; ++i) {  // 8 pixels x 64 bytes per store
      const int px = lane / 4 + 8 * i, c = lane % 4;
      *reinterpret_cast<uint4*>(f0 + px * 32 + c * 8) =
          *reinterpret_cast<const uint4*>(stage + px * 64 + ((c ^ (px / 2 % 4)) * 16));
    }
    __syncwarp();
  }
}

// aliked_score_f32: a block owns a strip of SW output columns and RCH output rows and walks down it, two rows per step.
// Step s computes rows 2s, 2s + 1 of every stage, each stage 4 rows behind the one before, in rings of RING rows in
// shared memory with one barrier per step:
//   X  (rows 2s, 2s + 1):        SELU(score1 + the coarse terms upsampled), 8 channels, SW + 6 columns (all warps)
//   C1 (rows 2s - 4, 2s - 3):    SELU(conv 8->4), SW + 4 columns, reads X rows 2s - 4 .. 2s - 1 (warps 0-1)
//   C2 (rows 2s - 8, 2s - 7):    SELU(conv 4->4), SW + 2 columns, reads C1 rows 2s - 8 .. 2s - 5 (warps 2-3)
//   C3 (rows 2s - 12, 2s - 11):  sigmoid(conv 4->1), SW columns, reads C2 rows; writes the unpadded map (warps 4-5)
// A convolution thread computes both rows of one column (all output channels), so every loaded input feeds both. X
// reads the coarse terms from shared memory: levels 8 and 32 as the block's whole windows (loaded first), level 2 as
// a ring of 4 window rows (a step loads the next step's new row into registers and stores it before the barrier);
// score1 is loaded a step ahead. Per output: the FMA order (ci, ky, kx) and the upsampling expressions of a plain
// per-pixel loop.
namespace score {
constexpr int NT = 256;
constexpr int SW = 58, RCH = 96, RING = 6;
constexpr int XW = SW + 6, C1W = SW + 4, C2W = SW + 2;  // the stages' columns: 3-, 2- and 1-pixel halos
constexpr int RW = 64;                                  // ring row stride
constexpr int NSTEP = (RCH + 12) / 2 + 1;
static_assert(XW <= RW && 8 * XW == 2 * NT && RING >= 6 && RCH % 2 == 0, "X: a column, 2 channels per thread and row");
// coarse columns (levels 2, 8, 32) and rows (levels 8, 32) that XW columns and RCH + 6 rows touch: the align_corners
// scales are below 1/2, 1/8 and 1/32, so n pixels touch at most ceil((n - 1) / s) + 2
constexpr int K2C = (XW - 1 + 1) / 2 + 2, K8C = (XW - 1 + 7) / 8 + 2, K32C = (XW - 1 + 31) / 32 + 2;
constexpr int K8R = (RCH + 5 + 7) / 8 + 2, K32R = (RCH + 5 + 31) / 32 + 2;
static_assert(8 * K2C <= 2 * NT, "a level-2 row in two loads per thread");
__device__ __forceinline__ int slot(int r) { return r % RING; }  // r >= 0
__device__ __forceinline__ Axis shifted(Axis a, int o) {
  a.i0 -= o;
  a.i1 -= o;
  return a;
}
}  // namespace score

// score1 [B, 8, hp, wp] (aliked_stem_f32), t2 [B, 8, hp / 2, wp / 2], t3 [B, 8, hp / 8, wp / 8],
// t4 [B, 8, hp / 32, wp / 32]: the coarse levels' score_head[0] terms, contiguous, or channels last if nhwc.
// out [B, 1, h, w]: the unpadded score map. grid (ceil(wp / 58), ceil(hp / 96), B), block 256.
extern "C" __global__ void __launch_bounds__(score::NT, 2) aliked_score_f32(const float* __restrict__ score1,
                                                                             const float* __restrict__ t2,
                                                                             const float* __restrict__ t3,
                                                                             const float* __restrict__ t4, int hp,
                                                                             int wp, int h, int w, int pad_top,
                                                                             int pad_left, int nhwc,
                                                                             const float* __restrict__ params,
                                                                             float* __restrict__ out) {
  using namespace score;
  __shared__ __align__(16) float wsm[Q_ALL];
  __shared__ float xs[RING][8][RW];
  __shared__ float c1s[RING][4][RW];
  __shared__ float c2s[RING][4][RW];
  __shared__ float l2s[4][8][K2C];  // level-2 window rows, ring by row % 4
  __shared__ float l8s[8][K8R][K8C];
  __shared__ float l32s[8][K32R][K32C];
  const int tid = threadIdx.x, warp = tid / 32;
  const int b = blockIdx.z;
  const int y0 = blockIdx.y * RCH, x0 = blockIdx.x * SW;
  for (int i = tid; i < Q_ALL; i += NT) wsm[i] = params[i];
  const size_t plane = static_cast<size_t>(hp) * wp;
  const int h2 = hp / 2, w2 = wp / 2, h8 = hp / 8, w8 = wp / 8, h32 = hp / 32, w32 = wp / 32;
  const float* __restrict__ a1 = score1 + static_cast<size_t>(b) * 8 * plane;
  const float* __restrict__ a2 = t2 + static_cast<size_t>(b) * 8 * h2 * w2;
  const float* __restrict__ a3 = t3 + static_cast<size_t>(b) * 8 * h8 * w8;
  const float* __restrict__ a4 = t4 + static_cast<size_t>(b) * 8 * h32 * w32;
  float* __restrict__ o = out + static_cast<size_t>(b) * h * w;
  const int xc = tid % 64, xk = tid / 64;  // X: this thread's column and channels xk, xk + 4
  const int xpx = x0 - 3 + xc;
  const bool xcol = xc < XW && xpx >= 0 && xpx < wp;
  // the windows: X rows py in [pylo, pyhi], columns [pxlo, pxhi]
  const int pylo = max(y0 - 3, 0), pyhi = min(y0 + RCH + 2, hp - 1);
  const int pxlo = max(x0 - 3, 0), pxhi = min(x0 + SW + 2, wp - 1);
  const int c2 = axis(pxlo, w2, wp).i0, n2c = axis(pxhi, w2, wp).i1 - c2 + 1;
  const int r8 = axis(pylo, h8, hp).i0, c8 = axis(pxlo, w8, wp).i0;
  const int n8r = axis(pyhi, h8, hp).i1 - r8 + 1, n8c = axis(pxhi, w8, wp).i1 - c8 + 1;
  const int r32 = axis(pylo, h32, hp).i0, c32 = axis(pxlo, w32, wp).i0;
  const int n32r = axis(pyhi, h32, hp).i1 - r32 + 1, n32c = axis(pxhi, w32, wp).i1 - c32 + 1;
  const Axis x2 = shifted(axis(xpx, w2, wp), c2), x8 = shifted(axis(xpx, w8, wp), c8);
  const Axis x32 = shifted(axis(xpx, w32, wp), c32);
  // element (k, row, col) of a level's term (batch base p, hl x wl)
  auto at = [nhwc](const float* __restrict__ p, int k, int row, int col, int hl, int wl) {
    return nhwc ? p[(static_cast<size_t>(row) * wl + col) * 8 + k] : p[(static_cast<size_t>(k) * hl + row) * wl + col];
  };
  for (int i = tid; i < 8 * K8R * K8C; i += NT) {
    const int k = i / (K8R * K8C), rr = i / K8C % K8R, cc = i % K8C;
    if (rr < n8r && cc < n8c) l8s[k][rr][cc] = at(a3, k, r8 + rr, c8 + cc, h8, w8);
  }
  for (int i = tid; i < 8 * K32R * K32C; i += NT) {
    const int k = i / (K32R * K32C), rr = i / K32C % K32R, cc = i % K32C;
    if (rr < n32r && cc < n32c) l32s[k][rr][cc] = at(a4, k, r32 + rr, c32 + cc, h32, w32);
  }
  // level 2: step s's X reads rows up to need2(s); step s loads rows (l2hi, need2(s + 1)], at most one (scale < 1/2),
  // and the 4-row ring holds the rows step s reads and that one (they span at most 4: 3 rows' scale is < 3/2)
  auto need2 = [&](int st) { return axis(min(max(y0 - 2 + 2 * st, pylo), pyhi), h2, hp).i1; };
  int l2hi = need2(0);
  for (int row = axis(pylo, h2, hp).i0; row <= l2hi; ++row)
    for (int i = tid; i < 8 * K2C; i += NT) {
      const int k = i / K2C, cc = i % K2C;
      if (cc < n2c) l2s[row % 4][k][cc] = at(a2, k, row, c2 + cc, h2, w2);
    }
  auto load1 = [&](int st, float(&v)[2][2]) {  // score1 of step st's X values
#pragma unroll
    for (int dr = 0; dr < 2; ++dr) {
      const int t = 2 * st + dr, py = y0 - 3 + t;
      const bool ok = t < RCH + 6 && xcol && py >= 0 && py < hp;
#pragma unroll
      for (int c = 0; c < 2; ++c) v[dr][c] = ok ? a1[(xk + 4 * c) * plane + static_cast<size_t>(py) * wp + xpx] : 0.f;
    }
  };
  float s1n[2][2];
  load1(0, s1n);
  __syncthreads();  // the weights and windows

#pragma unroll 1
  for (int s = 0; s < NSTEP; ++s) {
    float s1c[2][2];
#pragma unroll
    for (int dr = 0; dr < 2; ++dr)
#pragma unroll
      for (int c = 0; c < 2; ++c) s1c[dr][c] = s1n[dr][c];
    load1(s + 1, s1n);
    const int nh = need2(s + 1);
    float l2n[2] = {0.f, 0.f};
    if (nh > l2hi) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int i = tid + j * NT, k = i / K2C, cc = i % K2C;
        if (i < 8 * K2C && cc < n2c) l2n[j] = at(a2, k, nh, c2 + cc, h2, w2);
      }
    }
#pragma unroll
    for (int dr = 0; dr < 2; ++dr) {  // X rows 2s, 2s + 1
      const int t = 2 * s + dr;
      if (t < RCH + 6) {
        const int py = y0 - 3 + t;
        float v[2] = {0.f, 0.f};
        if (xcol && py >= 0 && py < hp) {
          Axis y2 = axis(py, h2, hp);
          y2.i0 %= 4;
          y2.i1 %= 4;
          const Axis y8 = shifted(axis(py, h8, hp), r8), y32 = shifted(axis(py, h32, hp), r32);
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            const int k = xk + 4 * c;
            float a = s1c[dr][c];
            a = a + bilinear(&l2s[0][k][0], 8 * K2C, y2, x2);
            a = a + bilinear(&l8s[k][0][0], K8C, y8, x8);
            a = a + bilinear(&l32s[k][0][0], K32C, y32, x32);
            v[c] = selu(a);
          }
        }
        xs[slot(t)][xk][xc] = v[0];
        xs[slot(t)][xk + 4][xc] = v[1];
      }
    }
    if (warp < 2) {  // C1 rows 2s - 4, 2s - 3
      const int r = 2 * s - 4, col = tid;
      if (r >= 0 && r < RCH + 4 && col < C1W) {
        const int px = x0 - 2 + col;
        const bool cin = px >= 0 && px < wp;
        float a[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
        for (int ci = 0; ci < 8; ++ci) {
          float win[4][3];
#pragma unroll
          for (int yy = 0; yy < 4; ++yy)
#pragma unroll
            for (int kx = 0; kx < 3; ++kx) win[yy][kx] = xs[slot(r + yy)][ci][col + kx];
#pragma unroll
          for (int ky = 0; ky < 3; ++ky)
#pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
              const float4 wv = *reinterpret_cast<const float4*>(&wsm[Q_C1 + (ci * 9 + ky * 3 + kx) * 4]);
#pragma unroll
              for (int dr = 0; dr < 2; ++dr) {
                const float v = win[dr + ky][kx];
                a[dr][0] = fmaf(v, wv.x, a[dr][0]);
                a[dr][1] = fmaf(v, wv.y, a[dr][1]);
                a[dr][2] = fmaf(v, wv.z, a[dr][2]);
                a[dr][3] = fmaf(v, wv.w, a[dr][3]);
              }
            }
        }
#pragma unroll
        for (int dr = 0; dr < 2; ++dr) {
          const int py = y0 - 2 + r + dr;
          const bool in = cin && py >= 0 && py < hp;
#pragma unroll
          for (int oc = 0; oc < 4; ++oc) c1s[slot(r + dr)][oc][col] = in ? selu(a[dr][oc]) : 0.f;
        }
      }
    } else if (warp < 4) {  // C2 rows 2s - 8, 2s - 7
      const int r = 2 * s - 8, col = tid - 64;
      if (r >= 0 && r < RCH + 2 && col < C2W) {
        const int px = x0 - 1 + col;
        const bool cin = px >= 0 && px < wp;
        float a[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
        for (int ci = 0; ci < 4; ++ci) {
          float win[4][3];
#pragma unroll
          for (int yy = 0; yy < 4; ++yy)
#pragma unroll
            for (int kx = 0; kx < 3; ++kx) win[yy][kx] = c1s[slot(r + yy)][ci][col + kx];
#pragma unroll
          for (int ky = 0; ky < 3; ++ky)
#pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
              const float4 wv = *reinterpret_cast<const float4*>(&wsm[Q_C2 + (ci * 9 + ky * 3 + kx) * 4]);
#pragma unroll
              for (int dr = 0; dr < 2; ++dr) {
                const float v = win[dr + ky][kx];
                a[dr][0] = fmaf(v, wv.x, a[dr][0]);
                a[dr][1] = fmaf(v, wv.y, a[dr][1]);
                a[dr][2] = fmaf(v, wv.z, a[dr][2]);
                a[dr][3] = fmaf(v, wv.w, a[dr][3]);
              }
            }
        }
#pragma unroll
        for (int dr = 0; dr < 2; ++dr) {
          const int py = y0 - 1 + r + dr;
          const bool in = cin && py >= 0 && py < hp;
#pragma unroll
          for (int oc = 0; oc < 4; ++oc) c2s[slot(r + dr)][oc][col] = in ? selu(a[dr][oc]) : 0.f;
        }
      }
    } else if (warp < 6) {  // C3 rows 2s - 12, 2s - 11
      const int r = 2 * s - 12, col = tid - 128;
      if (r >= 0 && r < RCH && col < SW) {
        float a[2] = {0.f, 0.f};
#pragma unroll
        for (int ci = 0; ci < 4; ++ci) {
          float win[4][3];
#pragma unroll
          for (int yy = 0; yy < 4; ++yy)
#pragma unroll
            for (int kx = 0; kx < 3; ++kx) win[yy][kx] = c2s[slot(r + yy)][ci][col + kx];
#pragma unroll
          for (int ky = 0; ky < 3; ++ky)
#pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
              const float wv = wsm[Q_C3 + ci * 9 + ky * 3 + kx];
#pragma unroll
              for (int dr = 0; dr < 2; ++dr) a[dr] = fmaf(win[dr + ky][kx], wv, a[dr]);
            }
        }
#pragma unroll
        for (int dr = 0; dr < 2; ++dr) {
          const int y = y0 + r + dr - pad_top, x = x0 + col - pad_left;
          if (y0 + r + dr < hp && x0 + col < wp && y >= 0 && y < h && x >= 0 && x < w)
            o[static_cast<size_t>(y) * w + x] = 1.f / (1.f + expf(-a[dr]));
        }
      }
    }
    if (nh > l2hi) {  // the next step's level-2 row (no step reads its slot before the barrier)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int i = tid + j * NT, k = i / K2C, cc = i % K2C;
        if (i < 8 * K2C && cc < n2c) l2s[nh % 4][k][cc] = l2n[j];
      }
      l2hi = nh;
    }
    __syncthreads();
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
