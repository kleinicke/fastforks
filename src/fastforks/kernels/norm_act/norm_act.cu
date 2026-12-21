#include <cuda_fp16.h>
#include <stdint.h>

// Channels-last fp16 GroupNorm + SiLU apply with a fixed channel pack per thread: blocks of `packs * R` threads
// (packs = channels / 8, one 16-byte pack each), grid (pixel blocks, batch). The per-channel factors are loaded once
// per thread, so the loop body is one 16-byte load, the arithmetic and one 16-byte store (group_silu's apply pays a
// 64-bit index division and eight statistics loads per pack). The per-element arithmetic is that of group_silu's
// normalize_silu8 (same bits).

constexpr int UNROLL = 2;

template <class F>
__device__ __forceinline__ void apply_cl(const uint4* src, uint4* dst, int packs, int spatial, F f) {
    const int R = blockDim.x / packs, r = threadIdx.x / packs, step = gridDim.x * R;
    for (int p = blockIdx.x * R + r; p < spatial; p += step * UNROLL) {
        uint4 v[UNROLL];
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u)
            if (p + u * step < spatial) v[u] = src[(int64_t)(p + u * step) * packs];
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            if (p + u * step >= spatial) break;
            const half* h = reinterpret_cast<const half*>(&v[u]);
            uint4 o;
            half* oh = reinterpret_cast<half*>(&o);
            #pragma unroll
            for (int j = 0; j < 8; ++j) oh[j] = f(__half2float(h[j]), j);
            dst[(int64_t)(p + u * step) * packs] = o;
        }
    }
}

// GroupNorm + SiLU (normalize_silu8): stats [n * groups] (mean, rstd) fp32, weight / bias [channels] fp16.
extern "C" __global__ void gn_silu_cl(const half* x, half* out, const float2* stats, const half* weight,
                                      const half* bias, int channels, int width, int spatial) {
    const int packs = channels / 8, pack = threadIdx.x % packs, groups = channels / width;
    float mean[8], rstd[8], w[8], b[8];
    const uint4 wv = reinterpret_cast<const uint4*>(weight)[pack], bv = reinterpret_cast<const uint4*>(bias)[pack];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float2 g = stats[blockIdx.y * groups + (pack * 8 + j) / width];
        mean[j] = g.x;
        rstd[j] = g.y;
        w[j] = __half2float(reinterpret_cast<const half*>(&wv)[j]);
        b[j] = __half2float(reinterpret_cast<const half*>(&bv)[j]);
    }
    const int64_t base = (int64_t)blockIdx.y * spatial * packs + pack;
    apply_cl(reinterpret_cast<const uint4*>(x) + base, reinterpret_cast<uint4*>(out) + base, packs, spatial,
             [&](float v, int j) {
                 float y = (v - mean[j]) * rstd[j];
                 y = fmaf(y, w[j], b[j]);
                 return __float2half_rn(y / (1.f + expf(-y)));
             });
}

// Channels-last fp16 InstanceNorm apply + PReLU in place (DISK's U-Net blocks): `v = fp16(x * s[n, c] + t[n, c])`
// as the per-sample affine epilogue writes it, then torch's fp16 prelu `v > 0 ? v : fp16(w[c] * v)`. One pass over
// the map and all samples in one launch, instead of one epilogue per sample and a PReLU pass.
// x [N, H, W, C] contiguous, C % 8 == 0; s, t fp32 [N, C]; w fp32 [C]; spatial = H * W.
extern "C" __global__ void in_prelu_cl(__half* __restrict__ x, const float* __restrict__ s,
                                       const float* __restrict__ t, const float* __restrict__ w, long long vectors,
                                       long long spatial, int C) {
    const int packs = C / 8;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < vectors;
         i += (long long)gridDim.x * blockDim.x) {
        const int c0 = (int)(i % packs) * 8;
        const long long n = i / packs / spatial;
        uint4 raw = reinterpret_cast<uint4*>(x)[i];
        __half* h = reinterpret_cast<__half*>(&raw);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = __half2float(h[j]);
            v = __fadd_rn(__fmul_rn(v, s[n * C + c0 + j]), t[n * C + c0 + j]);  // two roundings, as the epilogue
            v = __half2float(__float2half(v));
            h[j] = v > 0.f ? __float2half(v) : __float2half(w[c0 + j] * v);
        }
        reinterpret_cast<uint4*>(x)[i] = raw;
    }
}
