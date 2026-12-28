// ALIKED's kernels for AMD GPUs: the score head with its weights in scalar registers, the float16 stem and block2 on the matrix
// instructions of RDNA 3 (`../hip/wmma.h`).
#include "aliked_stem.cu"
#include "wmma.h"

namespace score {
typedef const __attribute__((address_space(4))) float* Weights;  // the same for a whole wave: read by scalar loads

// a[dr][oc] += the 3 x 3 convolution (weights [ci][tap][oc]) at column `col` of rows r + dr, in the order (ci, ky, kx). One input
// channel at a time: unrolled, its loads all run ahead, more than the registers hold.
template <int CI, int CO>
__device__ __forceinline__ void conv_rows(const float (&in)[RING][CI][RW], Weights w, int r, int col, float (&a)[2][CO]) {
#pragma unroll 1
  for (int ci = 0; ci < CI; ++ci, w += 9 * CO)
#pragma unroll
    for (int yy = 0; yy < 4; ++yy)
#pragma unroll
      for (int kx = 0; kx < 3; ++kx) {
        const float v = in[slot(r + yy)][ci][col + kx];
#pragma unroll
        for (int dr = 0; dr < 2; ++dr)
          if (yy - dr >= 0 && yy - dr < 3)
#pragma unroll
            for (int oc = 0; oc < CO; ++oc) a[dr][oc] = fmaf(v, w[((yy - dr) * 3 + kx) * CO + oc], a[dr][oc]);
      }
}

// SELU(a) as rows r, r + 1 of a stage whose row and column 0 are the padded image's (y0, x0); zeros outside the image.
__device__ __forceinline__ void store_rows(float (&to)[RING][4][RW], const float (&a)[2][4], int r, int col, int y0, int x0, int hp, int wp) {
#pragma unroll
  for (int dr = 0; dr < 2; ++dr) {
    const int py = y0 + r + dr, px = x0 + col;
    const bool in = py >= 0 && py < hp && px >= 0 && px < wp;
#pragma unroll
    for (int oc = 0; oc < 4; ++oc) to[slot(r + dr)][oc][col] = in ? selu(a[dr][oc]) : 0.f;
  }
}
}  // namespace score

// `aliked_score_f32`, step for step.
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(score::NT, score::NT))) void aliked_score_amd(
    const float* __restrict__ score1, const float* __restrict__ t2, const float* __restrict__ t3, const float* __restrict__ t4, int hp,
    int wp, int h, int w, int pad_top, int pad_left, int nhwc, const float* __restrict__ params, float* __restrict__ out) {
  using namespace score;
  const Weights weights = (Weights)params;
  __shared__ float xs[RING][8][RW];
  __shared__ float c1s[RING][4][RW];
  __shared__ float c2s[RING][4][RW];
  __shared__ float l2s[4][8][K2C];  // level-2 window rows, ring by row % 4
  __shared__ float l8s[8][K8R][K8C];
  __shared__ float l32s[8][K32R][K32C];
  const int tid = threadIdx.x, warp = tid / 32;
  const int b = blockIdx.z;
  const int y0 = blockIdx.y * RCH, x0 = blockIdx.x * SW;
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
  __syncthreads();  // the windows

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
        float a[2][4] = {};
        conv_rows(xs, weights + Q_C1, r, col, a);
        store_rows(c1s, a, r, col, y0 - 2, x0 - 2, hp, wp);
      }
    } else if (warp < 4) {  // C2 rows 2s - 8, 2s - 7
      const int r = 2 * s - 8, col = tid - 64;
      if (r >= 0 && r < RCH + 2 && col < C2W) {
        float a[2][4] = {};
        conv_rows(c1s, weights + Q_C2, r, col, a);
        store_rows(c2s, a, r, col, y0 - 1, x0 - 1, hp, wp);
      }
    } else if (warp < 6) {  // C3 rows 2s - 12, 2s - 11
      const int r = 2 * s - 12, col = tid - 128;
      if (r >= 0 && r < RCH && col < SW) {
        float a[2][1] = {};
        conv_rows(c2s, weights + Q_C3, r, col, a);
#pragma unroll
        for (int dr = 0; dr < 2; ++dr) {
          const int y = y0 + r + dr - pad_top, x = x0 + col - pad_left;
          if (y0 + r + dr < hp && x0 + col < wp && y >= 0 && y < h && x >= 0 && x < w)
            o[static_cast<size_t>(y) * w + x] = 1.f / (1.f + expf(-a[dr][0]));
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

// The stages of the float16 ALIKED on matrix instructions. A wave computes 16 pixels (lane & 15) of a product W x, W's rows the output
// channels: a lane gets the channels 16 o + 2 e + upper() of its pixel, and `all` gives it the opposite lane's too.
namespace fine {
DEVICE Half16 selu_all(Float8 v) {  // the 16 channels, rounded
  Half8 h;
#pragma unroll
  for (int e = 0; e < 8; ++e) h[e] = (_Float16)selu_ex2(v[e]);
  return all(h);
}
// Channels 0-7 by the lower lanes, 8-15 by the upper ones.
DEVICE void store16(__half* to, Half16 v) {
  const Half8 low = __builtin_shufflevector(v, v, 0, 1, 2, 3, 4, 5, 6, 7), high = __builtin_shufflevector(v, v, 8, 9, 10, 11, 12, 13, 14, 15);
  *reinterpret_cast<Aligned8*>(to + (upper() ? 8 : 0)) = in_upper(high, low);
}
DEVICE Half16 row16(const __half* p) { return *reinterpret_cast<const Aligned16*>(p); }
// The mean of `v` and its neighbours in a row of N x N pixels, whose N rows are summed: valid in the lanes of the cells' first pixels.
template <int N>
DEVICE Float8 across(Float8 v) {
#pragma unroll
  for (int e = 0; e < 8; ++e) {
#pragma unroll
    for (int o = 1; o < N; o *= 2) v[e] += __shfl_xor_sync(0xffffffffu, v[e], o);
    v[e] *= 1.f / (N * N);
  }
  return v;
}
DEVICE Half16 round_all(Float8 v) { return all(__builtin_convertvector(v, Half8)); }
}  // namespace fine

// `aliked_stem_fine_f16`: its tile, a wave for 4 of the rows.
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(128, 128))) void aliked_stem_fine_amd(
    const float* __restrict__ image, int h, int w, int pad_top, int pad_left, int hp, int wp, const float* __restrict__ params,
    __half* __restrict__ pooled, float* __restrict__ score1, __half* __restrict__ out) {
  using namespace fine;
  __shared__ __align__(16) _Float16 img[IH * IW][4];
  __shared__ __align__(16) __half act[NA * 16];
  const int tid = threadIdx.x, warp = tid / 32, lane = tid & 15, up = upper() ? 1 : 0;
  const int b = blockIdx.z, y0 = blockIdx.y * TH, x0 = blockIdx.x * TW;
  const float* __restrict__ im = image + static_cast<size_t>(b) * 3 * h * w;
  for (int i = tid; i < IH * IW; i += 128) {
    const int py = y0 - 2 + i / IW, px = x0 - 2 + i % IW;
    const bool in = py >= 0 && py < hp && px >= 0 && px < wp;  // else block1.conv1's zero padding
    const int sy = min(max(py - pad_top, 0), h - 1), sx = min(max(px - pad_left, 0), w - 1);
#pragma unroll
    for (int c = 0; c < 3; ++c) img[i][c] = in ? (_Float16)im[(static_cast<size_t>(c) * h + sy) * w + sx] : (_Float16)0;
  }
  auto affine = [&](Float8 v, int scale, int shift) {
#pragma unroll
    for (int e = 0; e < 8; ++e) v[e] = fmaf(v[e], params[scale + 2 * e + up], params[shift + 2 * e + up]);
    return v;
  };
  __syncthreads();
  {  // conv1 + bn1 + SELU on the 612 positions; k = tap * 3 + ci
    Half16 weight[2] = {};
#pragma unroll
    for (int k = 0; k < 27; ++k) weight[k / 16][k % 16] = (_Float16)params[P_W1 + (k % 3 * 9 + k / 3) * 16 + lane];
#pragma unroll 1
    for (int mt = warp; mt < MT1; mt += 4) {
      const int p = min(mt * 16 + lane, NA - 1), py = y0 - 1 + p / AW, px = x0 - 1 + p % AW;
      Half16 x[2] = {};
#pragma unroll
      for (int k = 0; k < 27; ++k) x[k / 16][k % 16] = img[(p / AW + k / 9) * IW + p % AW + k / 3 % 3][k % 3];
      const Float8 v = multiply(weight[1], x[1], multiply(weight[0], x[0], Float8{}));
      const Half16 a = selu_all(affine(v, P_S1, P_T1));
      if (mt * 16 + lane < NA) store16(act + p * 16, py >= 0 && py < hp && px >= 0 && px < wp ? a : Half16{});
    }
  }
  Half16 conv[9], project[2], term[2];
#pragma unroll
  for (int k = 0; k < 16; ++k) {
#pragma unroll
    for (int tap = 0; tap < 9; ++tap) conv[tap][k] = (_Float16)params[P_W2 + (k * 9 + tap) * 16 + lane];
#pragma unroll
    for (int o = 0; o < 2; ++o) {
      project[o][k] = (_Float16)params[P_WL + (o * 16 + lane) * 16 + k];
      term[o][k] = lane < 8 ? (_Float16)params[P_WS + (o * 16 + k) * 8 + lane] : (_Float16)0;
    }
  }
  __syncthreads();
#pragma unroll 1
  for (int part = 0; part < 4; ++part) {  // 2 rows of 16 pixels
    const int y = 4 * warp + part / 2 * 2, x = part % 2 * 16 + lane, X = x0 + x;
    Float8 v[2] = {};
#pragma unroll
    for (int tap = 0; tap < 9; ++tap)
#pragma unroll
      for (int dy = 0; dy < 2; ++dy) v[dy] = multiply(conv[tap], row16(act + ((y + dy + tap / 3) * AW + x + tap % 3) * 16), v[dy]);
#pragma unroll
    for (int dy = 0; dy < 2; ++dy) {
      v[dy] = affine(v[dy], P_S2, P_T2);
#pragma unroll
      for (int e = 0; e < 8; ++e) v[dy][e] = selu_ex2(v[dy][e]);
    }
    const Half16 mean = round_all(across<2>(v[0] + v[1]));
    if (lane % 2 == 0) store16(pooled + ((static_cast<size_t>(b) * (hp / 2) + (y0 + y) / 2) * (wp / 2) + X / 2) * 16, mean);
#pragma unroll
    for (int dy = 0; dy < 2; ++dy) {  // the projection (16 -> 32) + SELU, and the score term (32 -> 8) of it
      const Half16 x1 = round_all(v[dy]);
      const size_t at = static_cast<size_t>(y0 + y + dy) * wp + X;
      Float8 s = {};
#pragma unroll
      for (int o = 0; o < 2; ++o) {
        const Half16 f = selu_all(multiply(project[o], x1, Float8{}));
        store16(out + (static_cast<size_t>(b) * hp * wp + at) * 32 + o * 16, f);
        s = multiply(term[o], f, s);
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) score1[(static_cast<size_t>(b) * 8 + 2 * e + up) * hp * wp + at] = s[e];
    }
  }
}

// `aliked_block2_f16`: its tile, a wave for 4 of the rows. params: `_rows` in __init__.py, then the same fp32 vectors.
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(128, 128))) void aliked_block2_amd(
    const __half* __restrict__ x, int hp2, int wp2, const uint32_t* __restrict__ params, __half* __restrict__ level2,
    __half* __restrict__ pool4) {
  using namespace fine;
  using namespace b2;
  constexpr int CONV1 = 0, CONV2 = 9, SKIP = 27, PROJECT = 28, PASS = 3;  // the first steps of k16; conv1's tiles of a wave at once
  __shared__ __align__(16) __half in[BIH * BIW * 16], mid[NM * 32];
  const int tid = threadIdx.x, warp = tid / 32, lane = tid & 15, up = upper() ? 1 : 0;
  const int b = blockIdx.z, y0 = blockIdx.y * BH, x0 = blockIdx.x * BW;
  const float* __restrict__ vec = reinterpret_cast<const float*>(params + NF * 64);
  auto weight = [&](int step, int o) { return Half16(*(GLOBAL Aligned16*)((Global)params + ((step * 2 + o) * 16 + lane) * 16)); };
  auto scale = [&](int which, int o, int e) { return vec[which * 32 + o * 16 + 2 * e + up]; };
  const __half* __restrict__ xb = x + static_cast<size_t>(b) * hp2 * wp2 * 16;
  for (int i = tid; i < BIH * BIW * 2; i += 128) {
    const int p = i / 2, py = y0 - 2 + p / BIW, px = x0 - 2 + p % BIW;
    const bool inside = py >= 0 && py < hp2 && px >= 0 && px < wp2;  // else conv1's zero padding
    const Aligned8 zero = {};
    *reinterpret_cast<Aligned8*>(in + i * 8) =
        inside ? *reinterpret_cast<const Aligned8*>(xb + (static_cast<size_t>(py) * wp2 + px) * 16 + i % 2 * 8) : zero;
  }
  __syncthreads();
#pragma unroll 1
  for (int first = warp; first < MT; first += 4 * PASS) {  // conv1 + bn1 + SELU
    Float8 v[PASS][2] = {};
    int at[PASS];
#pragma unroll
    for (int j = 0; j < PASS; ++j) at[j] = min((first + 4 * j) * 16 + lane, NM - 1);
#pragma unroll 1
    for (int tap = 0; tap < 9; ++tap) {
      const Half16 a0 = weight(CONV1 + tap, 0), a1 = weight(CONV1 + tap, 1);
#pragma unroll
      for (int j = 0; j < PASS; ++j) {
        const Half16 pixel = row16(in + ((at[j] / MW + tap / 3) * BIW + at[j] % MW + tap % 3) * 16);
        v[j][0] = multiply(a0, pixel, v[j][0]);
        v[j][1] = multiply(a1, pixel, v[j][1]);
      }
    }
#pragma unroll
    for (int j = 0; j < PASS; ++j) {
      const int py = y0 - 1 + at[j] / MW, px = x0 - 1 + at[j] % MW;
      const bool inside = py >= 0 && py < hp2 && px >= 0 && px < wp2;  // else conv2's zero padding
#pragma unroll
      for (int o = 0; o < 2; ++o) {
#pragma unroll
        for (int e = 0; e < 8; ++e) v[j][o][e] = fmaf(v[j][o][e], scale(0, o, e), scale(1, o, e));
        const Half16 a = selu_all(v[j][o]);
        if ((first + 4 * j) * 16 + lane < NM) store16(mid + at[j] * 32 + o * 16, inside ? a : Half16{});
      }
    }
  }
  __syncthreads();
  Float8 v[4][2] = {};  // of the tile rows 4 warp + r
#pragma unroll 1  // unrolled, the loads of all steps run ahead: more than the registers hold
  for (int step = 0; step < 18; ++step) {
    const Half16 a0 = weight(CONV2 + step, 0), a1 = weight(CONV2 + step, 1);
    const int tap = step / 2;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const Half16 pixel = row16(mid + ((4 * warp + r + tap / 3) * MW + lane + tap % 3) * 32 + step % 2 * 16);
      v[r][0] = multiply(a0, pixel, v[r][0]);
      v[r][1] = multiply(a1, pixel, v[r][1]);
    }
  }
#pragma unroll
  for (int o = 0; o < 2; ++o) {
    const Half16 skip = weight(SKIP, o);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
      for (int e = 0; e < 8; ++e) v[r][o][e] *= scale(2, o, e);
      v[r][o] = multiply(skip, row16(in + ((4 * warp + r + 2) * BIW + lane + 2) * 16), v[r][o]);
#pragma unroll
      for (int e = 0; e < 8; ++e) v[r][o][e] = selu_ex2(v[r][o][e] + scale(3, o, e));
    }
    const Half16 mean = round_all(across<4>(v[0][o] + v[1][o] + v[2][o] + v[3][o]));
    if (lane % 4 == 0)
      store16(pool4 + ((static_cast<size_t>(b) * (hp2 / 4) + y0 / 4 + warp) * (wp2 / 4) + (x0 + lane) / 4) * 32 + o * 16, mean);
  }
#pragma unroll
  for (int r = 0; r < 4; ++r) {  // the projection + SELU
    const Half16 low = round_all(v[r][0]), high = round_all(v[r][1]);
#pragma unroll
    for (int o = 0; o < 2; ++o)
      store16(level2 + ((static_cast<size_t>(b) * hp2 + y0 + 4 * warp + r) * wp2 + x0 + lane) * 32 + o * 16,
              selu_all(multiply(weight(PROJECT + 1, o), high, multiply(weight(PROJECT, o), low, Float8{}))));
  }
}
