// Small stereo building blocks for the max paths (NHWC fp16 inputs, fp32 accumulation), size-independent: the
// correlation cost volume (LAS2, CoEx), depthwise line convolutions (1xK / Kx1, LAS2's attention modules), the
// soft-argmax disparity regression and the superpixel upsampling (LAS2, CoEx). Launched on torch's current stream.
#include <cuda_fp16.h>

// Correlation volume. l, r: [N, H, W, C] fp16 (NHWC); out fp16 at element strides (sn, sy, sx, sd):
//   out[n, y, x, d] = scale * sum_c l[n, y, x, c] * r[n, y, x - d, c]   (0 for x < d), d < D
// (LAS2's build_correlation_volume: scale 1 / C; CoEx's CostVolume: scale 1). Block: 32 pixels x 32 disparities of
// one row; 256 threads, 4 pixels each; channels in chunks of 32 through shared memory.
#define CT 32
extern "C" __global__ void corr_volume(const __half* __restrict__ l, const __half* __restrict__ r,
                                       __half* __restrict__ out, int H, int W, int C, int D, long long sn,
                                       long long sy, long long sx, long long sd, float scale) {
  __shared__ float ls[CT][CT + 1];
  __shared__ float rs[2 * CT - 1][CT + 1];
  const int xtiles = (W + CT - 1) / CT;
  const int x0 = (blockIdx.x % xtiles) * CT, d0 = (blockIdx.x / xtiles) * CT;
  const long long row = blockIdx.y;  // n * H + y
  const __half* lrow = l + row * W * C;
  const __half* rrow = r + row * W * C;
  const int tid = threadIdx.x, dl = tid % CT, xg = tid / CT;  // xg: 0..7, pixels xg * 4 + i
  const int base = x0 - d0 - (CT - 1);                          // rs[j] = r[base + j]
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int c0 = 0; c0 < C; c0 += CT) {
    for (int i = tid; i < CT * CT; i += blockDim.x) {
      int xi = i / CT, ci = i % CT, x = x0 + xi, c = c0 + ci;
      ls[xi][ci] = (x < W && c < C) ? __half2float(lrow[(long long)x * C + c]) : 0.f;
    }
    for (int i = tid; i < (2 * CT - 1) * CT; i += blockDim.x) {
      int j = i / CT, ci = i % CT, x = base + j, c = c0 + ci;
      rs[j][ci] = (x >= 0 && x < W && c < C) ? __half2float(rrow[(long long)x * C + c]) : 0.f;
    }
    __syncthreads();
#pragma unroll 4
    for (int ci = 0; ci < CT; ++ci) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        int xl = xg * 4 + i;
        acc[i] += ls[xl][ci] * rs[xl - dl + CT - 1][ci];
      }
    }
    __syncthreads();
  }
  const int d = d0 + dl;
  if (d >= D) return;
  __half* o = out + (row / H) * sn + (row % H) * sy + d * sd;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int x = x0 + xg * 4 + i;
    if (x < W) o[x * sx] = __float2half(acc[i] * scale);
  }
}

// Depthwise line convolution, zero padding K / 2 (odd K), stride 1. x, y: [N, H, W, C] fp16 (NHWC); w: [K, C] fp32;
// b: [C] fp32 or null; res: like y or null (may alias y: each element is read before it is written).
//   y[n, h, w, c] = res[n, h, w, c] + b[c] + sum_k w[k, c] * x[n, h, w + k - K / 2, c]   (axis 0: along w, 1: along h)
// vec (C a multiple of 8, 16-byte aligned tensors): one thread per pixel and 8 channels, 16-byte loads and stores.
extern "C" __global__ void dw_line(const __half* __restrict__ x, const float* __restrict__ w,
                                   const float* __restrict__ b, const __half* res, __half* y, long long P, int H,
                                   int W, int C, int K, int axis, int vec) {
  const int half = K / 2;
  const int g = vec ? 8 : 1;  // channels per thread
  const int nc = C / g;
  const long long n_el = P * nc;
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n_el;
       i += (long long)gridDim.x * blockDim.x) {
    const long long p = i / nc;
    const int c = (int)(i - p * nc) * g;
    const int px = (int)(p % W), py = (int)((p / W) % H);
    const int pos = axis == 0 ? px : py, len = axis == 0 ? W : H;
    const long long step = axis == 0 ? (long long)C : (long long)W * C;
    const long long e = p * C + c;
    if (!vec) {
      float v = b ? b[c] : 0.f;
      for (int k = 0; k < K; ++k) {
        const int q = pos + k - half;
        if (q >= 0 && q < len) v += w[(long long)k * C + c] * __half2float(x[e + (long long)(k - half) * step]);
      }
      if (res) v += __half2float(res[e]);
      y[e] = __float2half(v);
      continue;
    }
    float a[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) a[j] = b ? b[c + j] : 0.f;
    const int k_lo = max(0, half - pos), k_hi = min(K, len - pos + half);
    for (int k = k_lo; k < k_hi; ++k) {
      const uint4 xv = *reinterpret_cast<const uint4*>(x + e + (long long)(k - half) * step);
      const __half2* xh = reinterpret_cast<const __half2*>(&xv);
      const float4 w0 = *reinterpret_cast<const float4*>(w + (long long)k * C + c);
      const float4 w1 = *reinterpret_cast<const float4*>(w + (long long)k * C + c + 4);
      const float2 x0 = __half22float2(xh[0]), x1 = __half22float2(xh[1]), x2 = __half22float2(xh[2]),
                   x3 = __half22float2(xh[3]);
      a[0] += w0.x * x0.x, a[1] += w0.y * x0.y, a[2] += w0.z * x1.x, a[3] += w0.w * x1.y;
      a[4] += w1.x * x2.x, a[5] += w1.y * x2.y, a[6] += w1.z * x3.x, a[7] += w1.w * x3.y;
    }
    if (res) {
      const uint4 rv = *reinterpret_cast<const uint4*>(res + e);
      const __half2* rh = reinterpret_cast<const __half2*>(&rv);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 r2 = __half22float2(rh[j]);
        a[2 * j] += r2.x, a[2 * j + 1] += r2.y;
      }
    }
    __align__(16) __half2 o[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = __floats2half2_rn(a[2 * j], a[2 * j + 1]);
    *reinterpret_cast<uint4*>(y + e) = *reinterpret_cast<const uint4*>(o);
  }
}

// Soft-argmax over the disparity axis (LAS2's softmax + disparity_regression; CoEx's top-k variant).
// cost: fp16 at element strides (sn, sd, sy, sx), [N, D, H, W]; out: fp32 [N, H, W] (dense), P = N * H * W.
//   topk <= 0: out = sum_d softmax_d(cost) * d
//   topk 1..8: the topk largest costs (lower d first on ties), out = sum_j softmax_j(cost[d_j]) * d_j
#define TOPK_MAX 8
extern "C" __global__ void soft_argmax(const __half* __restrict__ cost, float* __restrict__ out, long long P, int H,
                                       int W, int D, long long sn, long long sd, long long sy, long long sx,
                                       int topk) {
  for (long long p = blockIdx.x * (long long)blockDim.x + threadIdx.x; p < P;
       p += (long long)gridDim.x * blockDim.x) {
    const int x = (int)(p % W), y = (int)((p / W) % H);
    const long long n = p / ((long long)H * W);
    const __half* c = cost + n * sn + y * sy + x * sx;
    float r = 0.f;
    if (topk <= 0) {
      float m = -INFINITY;
      for (int d = 0; d < D; ++d) m = fmaxf(m, __half2float(c[d * sd]));
      float s = 0.f, sv = 0.f;
      for (int d = 0; d < D; ++d) {
        float e = expf(__half2float(c[d * sd]) - m);
        s += e;
        sv += e * (float)d;
      }
      r = sv / s;
    } else {
      float v[TOPK_MAX];
      int ix[TOPK_MAX];
      const int k = topk < D ? topk : D;
      for (int j = 0; j < k; ++j) v[j] = -INFINITY, ix[j] = -1;
      for (int d = 0; d < D; ++d) {  // insertion into the descending list; strict > keeps the lower d on ties
        float t = __half2float(c[d * sd]);
        if (ix[k - 1] >= 0 && !(t > v[k - 1])) continue;
        int j = k - 1;
        while (j > 0 && (ix[j - 1] < 0 || t > v[j - 1])) {
          v[j] = v[j - 1], ix[j] = ix[j - 1];
          --j;
        }
        v[j] = t, ix[j] = d;
      }
      float s = 0.f, sv = 0.f;
      for (int j = 0; j < k; ++j) {
        float e = expf(v[j] - v[0]);
        s += e;
        sv += e * (float)ix[j];
      }
      r = sv / s;
    }
    out[p] = r;
  }
}

// Superpixel (context) upsampling by an integer factor F with 9 softmax weights per output pixel (LAS2, CoEx):
//   out[n, Y, X] = scale * sum_k softmax_k(s[n, k, Y, X]) * low[n, Y / F + k / 3 - 1, X / F + k % 3 - 1]
// (0 outside low). low: fp32 [N, h, w] (dense); s: fp16 logits at element strides (sn, sk, sy, sx), [N, 9, h F, w F];
// out: fp32 [N, h F, w F] (dense), P = N * h F * w F.
extern "C" __global__ void spx_upsample(const float* __restrict__ low, const __half* __restrict__ s,
                                        float* __restrict__ out, long long P, int h, int w, int F, long long sn,
                                        long long sk, long long sy, long long sx, float scale) {
  const int Hh = h * F, Ww = w * F;
  for (long long p = blockIdx.x * (long long)blockDim.x + threadIdx.x; p < P;
       p += (long long)gridDim.x * blockDim.x) {
    const int X = (int)(p % Ww), Y = (int)((p / Ww) % Hh);
    const long long n = p / ((long long)Hh * Ww);
    const __half* sp = s + n * sn + Y * sy + X * sx;
    float l[9], m = -INFINITY;
#pragma unroll
    for (int k = 0; k < 9; ++k) m = fmaxf(m, l[k] = __half2float(sp[k * sk]));
    const int cy = Y / F, cx = X / F;
    const float* lo = low + n * h * w;
    float sum = 0.f, acc = 0.f;
#pragma unroll
    for (int k = 0; k < 9; ++k) {
      float e = expf(l[k] - m);
      sum += e;
      int yy = cy + k / 3 - 1, xx = cx + k % 3 - 1;
      if (yy >= 0 && yy < h && xx >= 0 && xx < w) acc += e * lo[(long long)yy * w + xx];
    }
    out[p] = scale * acc / sum;
  }
}

// spx_upsample with its logits made in the kernel: LAS2-H's `spx_gru` (ConvTranspose2d C -> 9, kernel 4, stride 2,
// padding 1) on the half-resolution features, then the softmax and the 3x3 mixing of `spx_upsample`:
//   s[k, Y, X] = b[k] + sum_{c, ky, kx} x[c, (Y + 1 - ky) / 2, (X + 1 - kx) / 2] * wt[ky, kx, c, k] (even, in range)
// x: fp16 [N, h2, w2, C] (channels-last, C % 8 == 0, 16-byte aligned); wt: fp32 [4, 4, C, 9]; b: fp32 [9];
// low: fp32 [N, h, w]; out: fp32 [N, 2 h2, 2 w2] = [N, h F, w F]. Dynamic shared memory: wt.
#define SPX_J 4  // spx_deconv_upsample: outputs per thread, same row and column parity (X, X + 2, ...)
extern "C" __global__ void spx_deconv_upsample(const __half* __restrict__ x, const float* __restrict__ wt,
                                               const float* __restrict__ b, const float* __restrict__ low,
                                               float* __restrict__ out, long long P, int C, int h2, int w2, int h,
                                               int w, int F, float scale) {
  extern __shared__ float ws[];
  for (int i = threadIdx.x; i < 16 * C * 9; i += blockDim.x) ws[i] = wt[i];
  __syncthreads();
  // work items: (n, Y, column parity, group of SPX_J columns of that parity); P = N * 2 h2 * 2 * G
  const int Hh = 2 * h2, Ww = 2 * w2, G = (w2 + SPX_J - 1) / SPX_J;
  for (long long p = blockIdx.x * (long long)blockDim.x + threadIdx.x; p < P;
       p += (long long)gridDim.x * blockDim.x) {
    const int g = (int)(p % G), px = (int)((p / G) % 2), Y = (int)((p / (2 * G)) % Hh);
    const long long n = p / (2LL * G * Hh);
    const int X0 = px + 2 * SPX_J * g;  // this thread's columns X0 + 2 j, j < SPX_J (those < Ww)
    float l[SPX_J][9];
#pragma unroll
    for (int j = 0; j < SPX_J; ++j)
#pragma unroll
      for (int k = 0; k < 9; ++k) l[j][k] = b[k];
#pragma unroll
    for (int ty = 0; ty < 2; ++ty) {
      const int ky = ((Y + 1) & 1) + 2 * ty, iy = (Y + 1 - ky) >> 1;
      if (iy < 0 || iy >= h2) continue;
#pragma unroll
      for (int tx = 0; tx < 2; ++tx) {
        const int kx = ((X0 + 1) & 1) + 2 * tx, ix0 = (X0 + 1 - kx) >> 1;  // column X0 + 2 j reads ix0 + j
        const __half* row = x + (n * h2 + iy) * (long long)w2 * C;
        const float* wp = ws + (ky * 4 + kx) * C * 9;
        for (int c8 = 0; c8 < C / 8; ++c8) {
          float f[SPX_J][8];
#pragma unroll
          for (int j = 0; j < SPX_J; ++j) {
            const int ix = ix0 + j;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (ix >= 0 && ix < w2) v = reinterpret_cast<const uint4*>(row + (long long)ix * C)[c8];
            const __half2* hv = reinterpret_cast<const __half2*>(&v);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const float2 t = __half22float2(hv[i]);
              f[j][2 * i] = t.x;
              f[j][2 * i + 1] = t.y;
            }
          }
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            const float* w0 = wp + (c8 * 8 + c) * 9;
#pragma unroll
            for (int k = 0; k < 9; ++k) {
              const float wk = w0[k];
#pragma unroll
              for (int j = 0; j < SPX_J; ++j) l[j][k] = fmaf(f[j][c], wk, l[j][k]);
            }
          }
        }
      }
    }
    const int cy = Y / F;
    const float* lo = low + n * h * w;
#pragma unroll
    for (int j = 0; j < SPX_J; ++j) {
      const int X = X0 + 2 * j;
      if (X >= Ww) break;
      float m = l[j][0];
#pragma unroll
      for (int k = 1; k < 9; ++k) m = fmaxf(m, l[j][k]);
      const int cx = X / F;
      float sum = 0.f, acc = 0.f;
#pragma unroll
      for (int k = 0; k < 9; ++k) {
        float e = expf(l[j][k] - m);
        sum += e;
        int yy = cy + k / 3 - 1, xx = cx + k % 3 - 1;
        if (yy >= 0 && yy < h && xx >= 0 && xx < w) acc += e * lo[(long long)yy * w + xx];
      }
      out[(n * Hh + Y) * (long long)Ww + X] = scale * acc / sum;
    }
  }
}

// Input stage of a stereo pair: replicate padding, scaling and normalisation in one pass. l, r: fp32 [N, 3, H, W]
// (dense); out: fp16 [2N, 3, Hp, Wp] channels-last (dense), left images first, the image placed at (top, left):
// out = (img[clamp(y - top), clamp(x - left)] * mul - mean[c]) / std[c]; ms: fp32 [2, 3] (mean, std).
extern "C" __global__ void norm_pad_pair(const float* __restrict__ l, const float* __restrict__ r,
                                         const float* __restrict__ ms, __half* __restrict__ out, long long N, int H,
                                         int W, int Hp, int Wp, int top, int left, float mul, int zero_fill) {
  const long long HW = (long long)H * W, HWp = (long long)Hp * Wp, P = 2 * N * HWp;
  for (long long p = blockIdx.x * (long long)blockDim.x + threadIdx.x; p < P;
       p += (long long)gridDim.x * blockDim.x) {
    const long long b = p / HWp, q = p - b * HWp;
    const int yu = (int)(q / Wp) - top, xu = (int)(q % Wp) - left;
    if (zero_fill && (yu < 0 || yu >= H || xu < 0 || xu >= W)) {  // zeros after the normalisation
      reinterpret_cast<uint4*>(out)[p] = make_uint4(0, 0, 0, 0);
      continue;
    }
    const int y = min(max(yu, 0), H - 1), x = min(max(xu, 0), W - 1);  // replicate
    const float* img = (b < N ? l + b * 3 * HW : r + (b - N) * 3 * HW) + (long long)y * W + x;
    __align__(16) __half v[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) v[c] = __float2half(c < 3 ? (img[c * HW] * mul - ms[c]) / ms[3 + c] : 0.f);
    reinterpret_cast<uint4*>(out)[p] = *reinterpret_cast<const uint4*>(v);
  }
}

// The features of n disparity hypotheses a pixel (NMRF, BridgeDepth): out [N * H * W, n, 2C + G] fp16 =
//   f1(x) | f2(x - d) | mean over the K channels of each of G groups of g1(x) * g2(x - d)
// f1, f2 [N, H, W, C], g1, g2 [N, H, W, G K] fp16 NHWC, C, G and K multiples of 8; d fp32 [N * H * W, n]. Linear along the
// row, zeros outside (grid_sample's padding_mode="zeros" with align_corners). One thread per 8 output channels, fp32 sums.
extern "C" __global__ void __launch_bounds__(256) hypotheses(const __half* __restrict__ f1, const __half* __restrict__ f2,
                                                             const __half* __restrict__ g1, const __half* __restrict__ g2,
                                                             const float* __restrict__ d, __half* __restrict__ out, int W,
                                                             int n, int C, int G, int K, long long total) {
  const int lanes = (2 * C + G) / 8;
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < total; i += gridDim.x * (long long)blockDim.x) {
    const long long row = i / lanes, p = row / n;
    const int c = (int)(i - row * lanes) * 8, x = (int)(p % W);
    uint4* to = reinterpret_cast<uint4*>(out + i * 8);
    if (c < C) {
      *to = *reinterpret_cast<const uint4*>(f1 + p * C + c);
      continue;
    }
    const float at = (float)x - d[row], left = floorf(at);
    const float w1 = at - left;
    // both ends of a cell are tested on their own: far disparities stay float, their int would overflow
    const bool in0 = left >= 0.f && left < (float)W, in1 = left >= -1.f && left < (float)(W - 1);
    const long long q = p - x + (in0 || in1 ? (int)left : 0);
    __align__(16) __half v[8];
    if (c < 2 * C) {
      const __half* from = f2 + q * C + c - C;
      __align__(16) __half a[8] = {}, b[8] = {};
      if (in0) *reinterpret_cast<uint4*>(a) = *reinterpret_cast<const uint4*>(from);
      if (in1) *reinterpret_cast<uint4*>(b) = *reinterpret_cast<const uint4*>(from + C);
#pragma unroll
      for (int e = 0; e < 8; ++e) v[e] = __float2half((in0 ? __half2float(a[e]) * (1.f - w1) : 0.f) + (in1 ? __half2float(b[e]) * w1 : 0.f));
    } else {
      const int GK = G * K;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        float s0 = 0.f, s1 = 0.f;
        for (int k = 0; k < K; k += 8) {
          const int o = (c - 2 * C + e) * K + k;
          __align__(16) __half l[8], a[8] = {}, b[8] = {};
          *reinterpret_cast<uint4*>(l) = *reinterpret_cast<const uint4*>(g1 + p * GK + o);
          if (in0) *reinterpret_cast<uint4*>(a) = *reinterpret_cast<const uint4*>(g2 + q * GK + o);
          if (in1) *reinterpret_cast<uint4*>(b) = *reinterpret_cast<const uint4*>(g2 + (q + 1) * GK + o);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const float lv = __half2float(l[j]);
            s0 += lv * __half2float(a[j]);
            s1 += lv * __half2float(b[j]);
          }
        }
        v[e] = __float2half((s0 * (1.f - w1) + s1 * w1) / (float)K);
      }
    }
    *to = *reinterpret_cast<const uint4*>(v);
  }
}

// The inputs of a refinement network's first two convolutions (DLNR, AANet) from fp32 images [N, 3, H, W] and a disparity
// [N, 1, H, W], all dense: out [N * H * W, 16] fp16 = warped - left | left | 0 0 || m m' m 0 0 0 0 0, warped = right at
// x - d as grid_sample(border, align_corners=False) takes it from coordinates normalised with align_corners=True (that is
// what both upstreams do), m + m' = d * mul: two fp16 numbers with the precision of fp32.
extern "C" __global__ void refine_input(const float* __restrict__ left, const float* __restrict__ right,
                                        const float* __restrict__ disp, __half* __restrict__ out, int H, int W, float mul,
                                        long long total) {
  const long long HW = (long long)H * W;
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < total; i += gridDim.x * (long long)blockDim.x) {
    const long long n = i / HW, p = i - n * HW;
    const int row = (int)(p / W);
    const float d = disp[i], x = (float)(int)(p - (long long)row * W) - d;
    const float gx = 2.f * (x / (float)(W - 1)) - 1.f, gy = 2.f * ((float)row / (float)(H - 1)) - 1.f;
    const float px = fminf(fmaxf(((gx + 1.f) * W - 1.f) * 0.5f, 0.f), (float)(W - 1));
    const float py = fminf(fmaxf(((gy + 1.f) * H - 1.f) * 0.5f, 0.f), (float)(H - 1));
    const int x0 = (int)px, y0 = (int)py, x1 = min(x0 + 1, W - 1), y1 = min(y0 + 1, H - 1);
    const float wx = px - x0, wy = py - y0;
    __align__(16) __half v[16];
#pragma unroll
    for (int c = 0; c < 16; ++c) v[c] = __float2half(0.f);
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const float* from = right + n * 3 * HW + c * HW;
      const float *r0 = from + (long long)y0 * W, *r1 = from + (long long)y1 * W;
      const float warped = (r0[x0] * (1.f - wx) + r0[x1] * wx) * (1.f - wy) + (r1[x0] * (1.f - wx) + r1[x1] * wx) * wy;
      const float l = left[n * 3 * HW + c * HW + p];
      v[c] = __float2half(warped - l);
      v[3 + c] = __float2half(l);
    }
    const float m = d * mul;
    v[8] = v[10] = __float2half(m);
    v[9] = __float2half(m - __half2float(v[8]));
    reinterpret_cast<uint4*>(out)[2 * i] = reinterpret_cast<const uint4*>(v)[0];
    reinterpret_cast<uint4*>(out)[2 * i + 1] = reinterpret_cast<const uint4*>(v)[1];
  }
}
