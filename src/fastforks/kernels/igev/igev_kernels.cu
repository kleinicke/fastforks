// Small size-independent CUDA kernels for IGEV-family inference (NHWC fp16): the fused geometry + correlation lookup,
// pooling / interpolation straight into the GRU input buffers, instance-norm statistics. Source: our IGEV fork
// (cuda-kernels 25aeee1); `defom_lookup` from our DEFOM-Stereo fork.
#include <cuda_fp16.h>
#include <stdint.h>

#include "resize_into.h"

#define GRID_STRIDE(i, n) for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < (n); i += (long long)gridDim.x * blockDim.x)

// Combined geometry encoding volume lookup (IGEV), 2 pyramid levels, both volumes, = grid_sample bilinear
// (align_corners=True, zero padding) along the disparity / x axis. Only level 0 is stored (fp16); level-1 values
// are upstream's avg_pool(1x2) computed on the fly in fp32: v1[j] = (v0[2j] + v0[2j+1]) / 2, j < D0/2.
// One thread per (pixel, row): row jj = l * (C + 1) + j; j < C: geometry channel j, j == C: correlation.
// out [P, 2*(C+1)*K] fp16, channel order per level: geo (c*K + k), then corr (k)   (== upstream's cat/permute)
__device__ __forceinline__ float lvl_val(const __half* v, int i, int n, int l) {
    if (l == 0) return (i >= 0 && i < n) ? __half2float(v[i]) : 0.f;
    return (i >= 0 && i < n / 2) ? 0.5f * (__half2float(v[2 * i]) + __half2float(v[2 * i + 1])) : 0.f;
}

extern "C" __global__ void geo_lookup(const __half* __restrict__ g0, int C, int D0, const __half* __restrict__ c0,
                                      int W0, int Wimg, const float* __restrict__ disp, __half* __restrict__ out,
                                      long long P, int r) {
    const int K = 2 * r + 1;
    const int rows = 2 * (C + 1);
    GRID_STRIDE(i, P * rows) {
        long long p = i / rows;
        int jj = (int)(i - p * rows);
        int l = jj / (C + 1), j = jj - l * (C + 1);
        float sc = l ? 0.5f : 1.f;
        float d = disp[p] * sc;
        __half* o = out + p * (2 * (C + 1) * K) + l * (C + 1) * K + j * K;
        const __half* v;
        int n;
        float base;
        if (j < C) { v = g0 + (p * C + j) * D0; n = D0; base = d; }
        else { v = c0 + p * W0; n = W0; base = (float)(p % Wimg) * sc - d; }
        for (int k = 0; k < K; ++k) {
            float x = base + (float)(k - r);
            float xf = floorf(x);
            int x0 = (int)xf;
            float w = x - xf;
            o[k] = __float2half(lvl_val(v, x0, n, l) * (1.f - w) + lvl_val(v, x0 + 1, n, l) * w);
        }
    }
}

// ---- DEFOM-Stereo: CorrBlock1D lookup (grid_sample bilinear, align_corners=True, zero padding, single row), fp32
// volumes, fp16 NHWC output [P, ostride] (channels >= nch zero-filled).
// mode 0: 2 levels (c0 [P, W0], c1 = avg_pool [P, W1]), taps (k - r) + (x - d) / 2^l   (out: level-major, then k)
// mode 1: nsc scales on level 0, taps (k - r) + x - s_g * d                              (out: scale-major, then k)
extern "C" __global__ void defom_lookup(const float* __restrict__ c0, int W0, const float* __restrict__ c1, int W1,
                                        const float* __restrict__ disp, int Wimg, const float* __restrict__ scales,
                                        int nsc, __half* __restrict__ out, int ostride, long long P, int r, int mode) {
    const int K = 2 * r + 1;
    const int nch = (mode ? nsc : 2) * K;
    GRID_STRIDE(i, P * ostride) {
        long long p = i / ostride;
        int j = (int)(i - p * ostride);
        if (j >= nch) { out[i] = __float2half(0.f); continue; }
        int g = j / K, k = j - g * K;
        float x = (float)(p % Wimg), d = disp[p];
        const float* v;
        int n;
        float pos;
        if (mode) { v = c0 + p * W0; n = W0; pos = ((float)(k - r) + x) - scales[g] * d; }
        else if (g == 0) { v = c0 + p * W0; n = W0; pos = (float)(k - r) + (x - d); }
        else { v = c1 + p * W1; n = W1; pos = (float)(k - r) + (x - d) * 0.5f; }
        float xf = floorf(pos);
        int x0 = (int)xf;
        float w = pos - xf;
        float a = (x0 >= 0 && x0 < n) ? v[x0] : 0.f;
        float b = (x0 + 1 >= 0 && x0 + 1 < n) ? v[x0 + 1] : 0.f;
        out[i] = __float2half(a * (1.f - w) + b * w);
    }
}

// ---- Instance-norm statistics of a dense channels-last fp16 tensor [N, P, C] (C % 8 == 0, C <= 2048, 16-byte
// aligned), deterministic (no atomics). in_stats8: sample n = blockIdx.y, per-block sums of (x - x[n, 0, c])^{1, 2},
// 8 channels per thread (16-byte loads), fp32 per thread, fp64 across threads:
// part[(n * gridDim.x + blockIdx.x) * 2C + 2c + {0, 1}].
extern "C" __global__ void __launch_bounds__(256) in_stats8(const __half* __restrict__ x, long long P, int C,
                                                            double* __restrict__ part) {
    __shared__ float sm[256][17];  // per thread: 8 sums + 8 square sums (+1: no bank conflicts)
    const int CV = C / 8, rpb = blockDim.x / CV;  // rows per block step
    const int v = threadIdx.x % CV, r0 = threadIdx.x / CV, n = blockIdx.y;
    const __half* xs = x + (long long)n * P * C + v * 8;
    float sh[8], s1[8], s2[8];
    {
        uint4 u = *reinterpret_cast<const uint4*>(xs);
        const __half* h = reinterpret_cast<const __half*>(&u);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            sh[j] = __half2float(h[j]);
            s1[j] = s2[j] = 0.f;
        }
    }
    if (r0 < rpb) {
        for (long long p = (long long)blockIdx.x * rpb + r0; p < P; p += (long long)gridDim.x * rpb) {
            uint4 u = *reinterpret_cast<const uint4*>(xs + p * C);
            const __half2* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __half22float2(h[j]);
                float a = f.x - sh[2 * j], b = f.y - sh[2 * j + 1];
                s1[2 * j] += a;
                s2[2 * j] += a * a;
                s1[2 * j + 1] += b;
                s2[2 * j + 1] += b * b;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        sm[threadIdx.x][j] = s1[j];
        sm[threadIdx.x][8 + j] = s2[j];
    }
    __syncthreads();
    double* o = part + ((long long)n * gridDim.x + blockIdx.x) * 2 * C;
    for (int i = threadIdx.x; i < 2 * C; i += blockDim.x) {  // i = 2 c + {0: sum, 1: square sum}
        int c = i >> 1, q = i & 1, cv = c / 8, j = c % 8;
        double s = 0.0;
        for (int r = 0; r < rpb; ++r) s += sm[r * CV + cv][q * 8 + j];
        o[i] = s;
    }
}

// Sums the nblk block partials of in_stats8 in order, one thread per (n, c), NC = N * C:
// eps >= 0: s = rstd = 1 / sqrt(var + eps), t = -mean * rstd (the instance-norm affine); eps < 0: s = mean, t = var.
extern "C" __global__ void in_finish(const __half* __restrict__ x, const double* __restrict__ part, int nblk,
                                     long long P, int C, int NC, float eps, float* __restrict__ s,
                                     float* __restrict__ t) {
    GRID_STRIDE(i, NC) {
        int n = (int)(i / C), c = (int)(i - (long long)n * C);
        const double* q = part + (long long)n * nblk * 2 * C + 2 * c;
        double s1 = 0.0, s2 = 0.0;
        for (int b = 0; b < nblk; ++b) {
            s1 += q[(long long)b * 2 * C];
            s2 += q[(long long)b * 2 * C + 1];
        }
        double m = s1 / (double)P;
        float var = (float)fmax(s2 / (double)P - m * m, 0.0);
        float mean = (float)(m + (double)__half2float(x[(long long)n * P * C + c]));
        if (eps >= 0.f) {
            float r = rsqrtf(var + eps);
            s[i] = r;
            t[i] = -mean * r;
        } else {
            s[i] = mean;
            t[i] = var;
        }
    }
}
