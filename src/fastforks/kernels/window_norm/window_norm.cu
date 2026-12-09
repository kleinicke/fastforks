// FP16 residual add + row LayerNorm (FP32 moments) through the window layout of Swin / Hiera / ViTDet blocks.
// The normalisation is sr_norm's norm_impl (same operations in the same order: bit-equal outputs).
#include <cuda_fp16.h>

// Residual add + row LayerNorm, optionally through a window layout (Swin / Hiera / ViTDet `window_partition`).
// Token rows are [B, H, W] raster order; a window-ordered row is `window_partition`'s [B * windows, ws, ws] order of
// the zero-padded map (ws > 0). `flags` bit 0: `r` is window-ordered (`window_unpartition` + crop, then add); bit 1:
// `y` is written window-ordered (`layer_norm` then `window_partition`; padding rows are not written). `r` == null: no
// add (`s` must then be null). `s` (optional) receives `x + r` rounded to fp16 as PyTorch's add; the statistics are
// computed from those rounded values, so `y` equals `norm_impl` on `s` bit for bit.
__device__ __forceinline__ long long window_row(long long row, int H, int W, int ws) {
    if (ws <= 0)
        return row;
    const long long hw = (long long)H * W;
    const long long b = row / hw;
    const int rem = (int)(row - b * hw);
    const int yy = rem / W, xx = rem - (rem / W) * W;
    const int nh = (H + ws - 1) / ws, nw = (W + ws - 1) / ws;
    return (((b * nh + yy / ws) * nw + xx / ws) * ws + yy % ws) * ws + xx % ws;
}

template <int VPT, int VW, typename Vec>
__device__ __forceinline__ void add_norm_impl(const __half* __restrict__ x, const __half* __restrict__ r,
                                            const float* __restrict__ w, const float* __restrict__ b,
                                            __half* __restrict__ s, __half* __restrict__ y, long long M, int C,
                                            float eps, int G, int H, int W, int ws, int flags) {
    int lane_in_row = threadIdx.x % G;
    long long row = (blockIdx.x * (long long)blockDim.x + threadIdx.x) / G;
    bool valid = row < M;
    const long long wrow = valid ? window_row(row, H, W, ws) : 0;
    const long long rrow = (flags & 1) ? wrow : row;
    const long long yrow = (flags & 2) ? wrow : row;
    float v[VPT][VW];
    float sum = 0.f;
#pragma unroll
    for (int u = 0; u < VPT; ++u) {
        int c = (lane_in_row + u * G) * VW;
        if (valid && c < C) {
            Vec q = __ldg(reinterpret_cast<const Vec*>(x + row * C + c));
            const __half* hq = reinterpret_cast<const __half*>(&q);
            if (r != nullptr) {
                Vec qr = __ldg(reinterpret_cast<const Vec*>(r + rrow * C + c));
                const __half* hr = reinterpret_cast<const __half*>(&qr);
                __align__(16) __half packed[VW];
#pragma unroll
                for (int k = 0; k < VW; ++k) {
                    packed[k] = __float2half_rn(__half2float(hq[k]) + __half2float(hr[k]));
                    v[u][k] = __half2float(packed[k]);
                    sum += v[u][k];
                }
                if (s != nullptr)
                    *reinterpret_cast<Vec*>(s + row * C + c) = *reinterpret_cast<const Vec*>(packed);
            } else {
#pragma unroll
                for (int k = 0; k < VW; ++k) { v[u][k] = __half2float(hq[k]); sum += v[u][k]; }
            }
        } else {
#pragma unroll
            for (int k = 0; k < VW; ++k) v[u][k] = 0.f;
        }
    }
    for (int o = G / 2; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o, G);
    float mean = sum / C, ss = 0.f;
#pragma unroll
    for (int u = 0; u < VPT; ++u) {
        int c = (lane_in_row + u * G) * VW;
        if (c < C)
#pragma unroll
            for (int k = 0; k < VW; ++k) { float d = v[u][k] - mean; ss += d * d; }
    }
    for (int o = G / 2; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o, G);
    float rstd = rsqrtf(ss / C + eps);
    if (!valid) return;
#pragma unroll
    for (int u = 0; u < VPT; ++u) {
        int c = (lane_in_row + u * G) * VW;
        if (c >= C) continue;
        __align__(16) __half packed[VW];
#pragma unroll
        for (int k = 0; k < VW; ++k) {
            float t = (v[u][k] - mean) * rstd * w[c + k] + b[c + k];
            packed[k] = __float2half(t);
        }
        *reinterpret_cast<Vec*>(y + yrow * C + c) = *reinterpret_cast<const Vec*>(packed);
    }
}
#define ADD_K(V) extern "C" __global__ void __launch_bounds__(256) window_norm8_v##V(const __half* x, const __half* r, \
    const float* w, const float* b, __half* s, __half* y, long long M, int C, float eps, int G, int H, int W, int ws, \
    int flags) { add_norm_impl<V, 8, uint4>(x, r, w, b, s, y, M, C, eps, G, H, W, ws, flags); }
ADD_K(1)
ADD_K(2)
ADD_K(4)
ADD_K(8)
#undef ADD_K

#define ADD4_K(V) extern "C" __global__ void __launch_bounds__(256) window_norm4_v##V(const __half* x, const __half* r, \
    const float* w, const float* b, __half* s, __half* y, long long M, int C, float eps, int G, int H, int W, int ws, \
    int flags) { add_norm_impl<V, 4, uint2>(x, r, w, b, s, y, M, C, eps, G, H, W, ws, flags); }
ADD4_K(1)
ADD4_K(2)
ADD4_K(4)
ADD4_K(8)
#undef ADD4_K
