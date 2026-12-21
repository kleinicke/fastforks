// ALIKED's SDDH descriptor sampling from the four feature levels (fastforks.shared.aliked.lazy, LightGlue kernels).
//
// The levels are channels last ([H, W, 32] per image; the fine one at the padded size, the coarse ones at 1/2, 1/8,
// 1/32), float16 or float32. The normalized 128-channel descriptor map (the coarse levels upsampled bilinearly with
// align_corners, concatenated with the fine one, L2-normalized per pixel, cropped at (top, left)) is evaluated only at
// the pixels SDDH reads:
//   aliked_sddh_patch_*:  the 3 x 3 patch of each keypoint (get_patches' clamped corner) -> out [N, 128, 9]
//   aliked_sddh_sample_*: the M deformable samples of each keypoint (offsets clamped to +-max_offset, grid_sample
//                         bilinear with zero padding, align_corners) -> out [N, M, 128] (rows for sf_conv's GEMM)
// A block covers 32 points x 128 channels; each thread loads 16 channels of a pixel as vectors (8 thread rows).
#include <cuda_fp16.h>

namespace {

constexpr int kPoints = 32;  // points per block (threadIdx.x)
constexpr int kC = 128;
constexpr int kGroupC = 16;                 // channels per thread
constexpr int kGroups = kC / kGroupC;       // channel groups (threadIdx.y)
constexpr int kLevelGroups = 32 / kGroupC;  // groups per level
constexpr int kThreads = kPoints * kGroups;
constexpr int kMinBlocks = 2;  // 128 registers: two blocks per SM (one block: 255 registers, 1.5x slower)
constexpr int kPatch = 3;      // SDDH kernel_size
constexpr float kEps = 1e-12f;

// N consecutive channels at p as float32 (p aligned to the vector size)
template <int N>
__device__ __forceinline__ void ldv(const __half* p, float* f) {
  if constexpr (N % 8 == 0) {
#pragma unroll
    for (int i = 0; i < N / 8; ++i) {
      const uint4 u = __ldg(reinterpret_cast<const uint4*>(p) + i);
      const __half2* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 t = __half22float2(h[j]);
        f[8 * i + 2 * j] = t.x;
        f[8 * i + 2 * j + 1] = t.y;
      }
    }
  } else {
    const uint2 u = __ldg(reinterpret_cast<const uint2*>(p));
    const __half2* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float2 t = __half22float2(h[j]);
      f[2 * j] = t.x;
      f[2 * j + 1] = t.y;
    }
  }
}
template <int N>
__device__ __forceinline__ void ldv(const float* p, float* f) {
#pragma unroll
  for (int i = 0; i < N / 4; ++i) {
    const float4 t = __ldg(reinterpret_cast<const float4*>(p) + i);
    f[4 * i] = t.x;
    f[4 * i + 1] = t.y;
    f[4 * i + 2] = t.z;
    f[4 * i + 3] = t.w;
  }
}

// The K corner pixels' (padded rows Y, columns X) normalized values of this thread's channels, weighted by w and summed
// over the corners (K = 1: the value itself): store(c, value) for c = 0 .. kGroupC - 1 in order, if valid.
template <typename T, int K, class Store>
__device__ __forceinline__ void normalized(const T* __restrict__ fine, const T* __restrict__ l2, const T* __restrict__ l3,
                                           const T* __restrict__ l4, int hp, int wp, const int (&Y)[K],
                                           const int (&X)[K], const float (&w)[K], bool valid,
                                           Store store) {
  __shared__ float ss_all[kGroups][K][kPoints];
  const int g = threadIdx.y, lane = threadIdx.x, level = g / kLevelGroups, c0 = (g % kLevelGroups) * kGroupC;
  const int shift = level == 1 ? 1 : (level == 2 ? 3 : 5);
  const int hc = level ? hp >> shift : hp, wc = level ? wp >> shift : wp;
  const T* base = (level == 0 ? fine : (level == 1 ? l2 : (level == 2 ? l3 : l4))) + c0;
  float v[K][kGroupC], s[K];
  if (level == 0) {
#pragma unroll
    for (int k = 0; k < K; ++k) ldv<kGroupC>(base + ((long)Y[k] * wp + X[k]) * 32, v[k]);
  } else {
    // upsample_bilinear2d (align_corners): scale (in - 1) / (out - 1), source scale * index
    const float sy = hp > 1 ? (float)(hc - 1) / (float)(hp - 1) : 0.f;
    const float sx = wp > 1 ? (float)(wc - 1) / (float)(wp - 1) : 0.f;
#pragma unroll
    for (int k = 0; k < K; ++k) {
      const float ry = sy * Y[k], rx = sx * X[k];
      const int y1 = (int)ry, x1 = (int)rx;
      const long dx = x1 < wc - 1 ? 32 : 0, dy = y1 < hc - 1 ? (long)wc * 32 : 0;
      const float h1l = ry - y1, w1l = rx - x1, h0l = 1.f - h1l, w0l = 1.f - w1l;
      const T* p = base + ((long)y1 * wc + x1) * 32;
      float a[kGroupC], b[kGroupC], c[kGroupC], d[kGroupC];
      ldv<kGroupC>(p, a);
      ldv<kGroupC>(p + dx, b);
      ldv<kGroupC>(p + dy, c);
      ldv<kGroupC>(p + dy + dx, d);
#pragma unroll
      for (int j = 0; j < kGroupC; ++j)
        v[k][j] = fmaf(h0l, fmaf(w0l, a[j], __fmul_rn(w1l, b[j])), __fmul_rn(h1l, fmaf(w0l, c[j], __fmul_rn(w1l, d[j]))));
    }
  }
#pragma unroll
  for (int k = 0; k < K; ++k) {
    s[k] = 0.f;
#pragma unroll
    for (int c = 0; c < kGroupC; ++c) s[k] = fmaf(v[k][c], v[k][c], s[k]);
    ss_all[g][k][lane] = s[k];
  }
  __syncthreads();
  float norm[K];
#pragma unroll
  for (int k = 0; k < K; ++k) {
    float t = 0.f;
#pragma unroll
    for (int j = 0; j < kGroups; ++j) t = __fadd_rn(t, ss_all[j][k][lane]);
    norm[k] = fmaxf(sqrtf(t), kEps);
  }
  if (!valid) return;
#pragma unroll
  for (int c = 0; c < kGroupC; ++c) {
    float a = K == 1 ? __fdiv_rn(v[0][c], norm[0]) : __fmul_rn(__fdiv_rn(v[0][c], norm[0]), w[0]);
#pragma unroll
    for (int k = 1; k < K; ++k) a = __fadd_rn(a, __fmul_rn(__fdiv_rn(v[k][c], norm[k]), w[k]));
    store(c, a);
  }
}

template <typename T>
__device__ __forceinline__ void patch(const T* fine, const T* l2, const T* l3, const T* l4, int hp, int wp, int top,
                                      int left, int h, int w, const float* __restrict__ kpts, int n,
                                      float* __restrict__ out) {
  constexpr int kPix = kPatch * kPatch;
  const int i = blockIdx.x * kPoints + threadIdx.x;
  const bool valid = i < n * kPix;
  const int kp = valid ? i / kPix : 0, j = valid ? i - kp * kPix : 0;
  // get_patches: corner = (kpt.long() - ps / 2 + 1).long(), clamped to [0, size - 1 - ps]
  const long long lx = (long long)__ldg(kpts + 2 * kp), ly = (long long)__ldg(kpts + 2 * kp + 1);
  long long cx = (long long)((float)lx - 0.5f * kPatch + 1.f), cy = (long long)((float)ly - 0.5f * kPatch + 1.f);
  cx = cx < 0 ? 0 : (cx > w - 1 - kPatch ? w - 1 - kPatch : cx);
  cy = cy < 0 ? 0 : (cy > h - 1 - kPatch ? h - 1 - kPatch : cy);
  const int Y[1] = {(int)cy + j / kPatch + top}, X[1] = {(int)cx + j % kPatch + left};
  const float wt[1] = {1.f};
  float* o = out + (long)kp * kC * kPix + (long)threadIdx.y * kGroupC * kPix + j;
  normalized<T, 1>(fine, l2, l3, l4, hp, wp, Y, X, wt, valid, [&](int c, float a) { o[c * kPix] = a; });
}

template <typename T>
__device__ __forceinline__ void sample(const T* fine, const T* l2, const T* l3, const T* l4, int hp, int wp, int top,
                                       int left, int h, int w, const float* __restrict__ kpts,
                                       const float* __restrict__ off, int n, int m, float max_offset,
                                       float* __restrict__ out) {
  const int i = blockIdx.x * kPoints + threadIdx.x;
  const bool valid = i < n * m;
  const int kp = valid ? i / m : 0, p = valid ? i - kp * m : 0;
  // describe: pos = kpt + clamp(offset), 2 pos / wh - 1; grid_sample: ((g + 1) / 2) (size - 1)
  const float wm1 = (float)(w - 1), hm1 = (float)(h - 1);
  const float ox = fminf(fmaxf(__ldg(off + (long)kp * 2 * m + p), -max_offset), max_offset);
  const float oy = fminf(fmaxf(__ldg(off + (long)kp * 2 * m + m + p), -max_offset), max_offset);
  const float gx = __fsub_rn(__fdiv_rn(__fmul_rn(2.f, __fadd_rn(__ldg(kpts + 2 * kp), ox)), wm1), 1.f);
  const float gy = __fsub_rn(__fdiv_rn(__fmul_rn(2.f, __fadd_rn(__ldg(kpts + 2 * kp + 1), oy)), hm1), 1.f);
  const float ix = __fmul_rn(__fadd_rn(gx, 1.f) * 0.5f, wm1), iy = __fmul_rn(__fadd_rn(gy, 1.f) * 0.5f, hm1);
  const float x0 = floorf(ix), y0 = floorf(iy), x1 = x0 + 1.f, y1 = y0 + 1.f;
  const float wx0 = x1 - ix, wx1 = ix - x0, wy0 = y1 - iy, wy1 = iy - y0;
  const float cxs[4] = {x0, x1, x0, x1}, cys[4] = {y0, y0, y1, y1};
  const float ws[4] = {__fmul_rn(wx0, wy0), __fmul_rn(wx1, wy0), __fmul_rn(wx0, wy1), __fmul_rn(wx1, wy1)};
  int Y[4], X[4];
  float wt[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const bool inside = cxs[k] >= 0.f && cxs[k] <= wm1 && cys[k] >= 0.f && cys[k] <= hm1;
    wt[k] = inside ? ws[k] : 0.f;
    X[k] = (int)fminf(fmaxf(cxs[k], 0.f), wm1) + left;
    Y[k] = (int)fminf(fmaxf(cys[k], 0.f), hm1) + top;
  }
  float4* o = reinterpret_cast<float4*>(out + (long)i * kC + threadIdx.y * kGroupC);  // row kp * m + p
  float q[4];
  normalized<T, 4>(fine, l2, l3, l4, hp, wp, Y, X, wt, valid, [&](int c, float a) {
    q[c % 4] = a;
    if (c % 4 == 3) o[c / 4] = make_float4(q[0], q[1], q[2], q[3]);
  });
}

}  // namespace

#define PATCH_ARGS(T)                                                                                             \
  const T *fine, const T *l2, const T *l3, const T *l4, int hp, int wp, int top, int left, int h, int w,           \
      const float *kpts, int n, float *out
#define SAMPLE_ARGS(T)                                                                                            \
  const T *fine, const T *l2, const T *l3, const T *l4, int hp, int wp, int top, int left, int h, int w,           \
      const float *kpts, const float *off, int n, int m, float max_offset, float *out

extern "C" __global__ void __launch_bounds__(kThreads, kMinBlocks) aliked_sddh_patch_h(PATCH_ARGS(__half)) {
  patch(fine, l2, l3, l4, hp, wp, top, left, h, w, kpts, n, out);
}
extern "C" __global__ void __launch_bounds__(kThreads, kMinBlocks) aliked_sddh_patch_f(PATCH_ARGS(float)) {
  patch(fine, l2, l3, l4, hp, wp, top, left, h, w, kpts, n, out);
}
extern "C" __global__ void __launch_bounds__(kThreads, kMinBlocks) aliked_sddh_sample_h(SAMPLE_ARGS(__half)) {
  sample(fine, l2, l3, l4, hp, wp, top, left, h, w, kpts, off, n, m, max_offset, out);
}
extern "C" __global__ void __launch_bounds__(kThreads, kMinBlocks) aliked_sddh_sample_f(SAMPLE_ARGS(float)) {
  sample(fine, l2, l3, l4, hp, wp, top, left, h, w, kpts, off, n, m, max_offset, out);
}
