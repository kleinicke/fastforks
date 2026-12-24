// Resizes of the neighbouring level's state into the input of a ConvGRU (RAFT-Stereo, IGEV and FoundationStereo update
// blocks): `C` channels (a multiple of 8) of a channels-last fp16 map, from a pixel stride of `sstride` values into a
// slice `dst` of a wider map, and into `dst2` (or null) of the same pixel stride `dstride`: a GRU's two conv inputs
// [h | x] and [r * h | x].
#pragma once
#include <cuda_fp16.h>

#define RESIZE_THREADS(i, n) \
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < (n); i += (long long)gridDim.x * blockDim.x)

// avg_pool2d(kernel 3, stride 2, padding 1, count_include_pad)
extern "C" __global__ void pool2x_into(const __half* __restrict__ src, int sstride, int Hs, int Ws, __half* dst,
                                       __half* dst2, int dstride, int Hd, int Wd, int C) {
    const int CV = C / 8;  // 8 channels per thread
    RESIZE_THREADS(i, (long long)Hd * Wd * CV) {
        int c = (int)(i % CV) * 8;
        long long pd = i / CV;
        int y = (int)(pd / Wd), x = (int)(pd % Wd);
        float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int dy = 0; dy < 3; ++dy) {
            int sy = 2 * y - 1 + dy;
            if (sy < 0 || sy >= Hs) continue;
#pragma unroll
            for (int dx = 0; dx < 3; ++dx) {
                int sx = 2 * x - 1 + dx;
                if (sx < 0 || sx >= Ws) continue;
                uint4 v = *reinterpret_cast<const uint4*>(src + ((long long)sy * Ws + sx) * sstride + c);
                const __half* h = reinterpret_cast<const __half*>(&v);
#pragma unroll
                for (int k = 0; k < 8; ++k) s[k] += __half2float(h[k]);
            }
        }
        __align__(16) __half o[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) o[k] = __float2half(s[k] / 9.f);
        *reinterpret_cast<uint4*>(dst + pd * dstride + c) = *reinterpret_cast<const uint4*>(o);
        if (dst2) *reinterpret_cast<uint4*>(dst2 + pd * dstride + c) = *reinterpret_cast<const uint4*>(o);
    }
}

// bilinear, align_corners=True (PyTorch's formula)
extern "C" __global__ void interp_into(const __half* __restrict__ src, int sstride, int Hs, int Ws, __half* dst,
                                       __half* dst2, int dstride, int Hd, int Wd, int C) {
    float rh = Hd > 1 ? (float)(Hs - 1) / (float)(Hd - 1) : 0.f;
    float rw = Wd > 1 ? (float)(Ws - 1) / (float)(Wd - 1) : 0.f;
    const int CV = C / 8;  // 8 channels per thread
    RESIZE_THREADS(i, (long long)Hd * Wd * CV) {
        int c = (int)(i % CV) * 8;
        long long pd = i / CV;
        int y = (int)(pd / Wd), x = (int)(pd % Wd);
        float h1r = rh * (float)y, w1r = rw * (float)x;
        int h1 = (int)h1r, w1 = (int)w1r;
        int h1p = h1 < Hs - 1 ? 1 : 0, w1p = w1 < Ws - 1 ? 1 : 0;
        float h1l = h1r - (float)h1, w1l = w1r - (float)w1;
        float h0l = 1.f - h1l, w0l = 1.f - w1l;
        uint4 a = *reinterpret_cast<const uint4*>(src + ((long long)h1 * Ws + w1) * sstride + c);
        uint4 b = *reinterpret_cast<const uint4*>(src + ((long long)h1 * Ws + w1 + w1p) * sstride + c);
        uint4 cc = *reinterpret_cast<const uint4*>(src + ((long long)(h1 + h1p) * Ws + w1) * sstride + c);
        uint4 d = *reinterpret_cast<const uint4*>(src + ((long long)(h1 + h1p) * Ws + w1 + w1p) * sstride + c);
        const __half *v00 = reinterpret_cast<const __half*>(&a), *v01 = reinterpret_cast<const __half*>(&b);
        const __half *v10 = reinterpret_cast<const __half*>(&cc), *v11 = reinterpret_cast<const __half*>(&d);
        __align__(16) __half o[8];
#pragma unroll
        for (int k = 0; k < 8; ++k)
            o[k] = __float2half(h0l * (w0l * __half2float(v00[k]) + w1l * __half2float(v01[k])) +
                                h1l * (w0l * __half2float(v10[k]) + w1l * __half2float(v11[k])));
        *reinterpret_cast<uint4*>(dst + pd * dstride + c) = *reinterpret_cast<const uint4*>(o);
        if (dst2) *reinterpret_cast<uint4*>(dst2 + pd * dstride + c) = *reinterpret_cast<const uint4*>(o);
    }
}
