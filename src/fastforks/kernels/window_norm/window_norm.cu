// FP16 residual add + row LayerNorm (FP32 moments) through the window layout of Swin / Hiera / ViTDet blocks.
// The normalisation is sr_norm's norm_impl (same operations in the same order: bit-equal outputs).
#include <cuda_fp16.h>

// Residual add + row LayerNorm, optionally through a window layout (Swin / Hiera / ViTDet `window_partition`).
// Token rows are [B, H, W] raster order; a window-ordered row is `window_partition`'s [B * windows, ws, ws] order of
// the zero-padded map (ws > 0). `flags` bit 0: `r` is window-ordered (`window_unpartition` + crop, then add); bit 1:
// `y` is written window-ordered (`layer_norm` then `window_partition`; padding rows are not written). `r` == null: no
// add (`s` must then be null). `s` (optional) receives `x + r` rounded to fp16 as PyTorch's add; the statistics are
// computed from those rounded values, so `y` equals `norm_impl` on `s` bit for bit.
// SHIFT (the `s` kernels, Swin's shifted blocks): the window layout is that of the zero-padded map rolled by
// (-shift, -shift), `torch.roll(F.pad(x), (-shift, -shift), (1, 2))` before `window_partition`, and the reverse roll
// after `window_unpartition` (0 <= shift < ws).
template <bool SHIFT>
__device__ __forceinline__ long long window_row(long long row, int H, int W, int ws, int shift) {
    if (ws <= 0)
        return row;
    const long long hw = (long long)H * W;
    const long long b = row / hw;
    const int rem = (int)(row - b * hw);
    int yy = rem / W, xx = rem - (rem / W) * W;
    const int nh = (H + ws - 1) / ws, nw = (W + ws - 1) / ws;
    if (SHIFT) {  // the token's position in the rolled, padded map
        yy = yy >= shift ? yy - shift : yy - shift + nh * ws;
        xx = xx >= shift ? xx - shift : xx - shift + nw * ws;
    }
    return (((b * nh + yy / ws) * nw + xx / ws) * ws + yy % ws) * ws + xx % ws;
}

// The inverse (`flags` bit 2, SHIFT kernels only): the token row of window row `row`, and whether it is padding.
__device__ __forceinline__ long long source_row(long long row, int H, int W, int ws, int shift, bool* pad) {
    const int nh = (H + ws - 1) / ws, nw = (W + ws - 1) / ws, n = ws * ws;
    const long long per = (long long)nh * nw * n;
    const long long b = row / per;
    const int rem = (int)(row - b * per);
    const int win = rem / n, t = rem - win * n;
    int yy = (win / nw) * ws + t / ws + shift, xx = (win % nw) * ws + t % ws + shift;  // rolled -> padded map
    if (yy >= nh * ws) yy -= nh * ws;
    if (xx >= nw * ws) xx -= nw * ws;
    *pad = yy >= H || xx >= W;
    return (b * H + yy) * W + xx;
}

template <int VPT, int VW, typename Vec, bool SHIFT>
__device__ __forceinline__ void add_norm_impl(const __half* __restrict__ x, const __half* __restrict__ r,
                                            const float* __restrict__ w, const float* __restrict__ b,
                                            __half* __restrict__ s, __half* __restrict__ y, long long M, int C,
                                            float eps, int G, int H, int W, int ws, int flags, int shift) {
    int lane_in_row = threadIdx.x % G;
    long long row = (blockIdx.x * (long long)blockDim.x + threadIdx.x) / G;
    bool valid = row < M;
    // SHIFT kernels, `flags` bit 2 (with bit 1, no `r` / `s`): the rows are `y`'s window rows, `x` is gathered and the
    // padding rows are written as zeros (no zero-filled allocation)
    bool pad = false;
    long long xrow = row, wrow = 0;
    if (SHIFT && (flags & 4)) {
        wrow = row;
        if (valid)
            xrow = source_row(row, H, W, ws, shift, &pad);
    } else if (valid) {
        wrow = window_row<SHIFT>(row, H, W, ws, shift);
    }
    const long long rrow = (flags & 1) ? wrow : xrow;
    const long long yrow = (flags & 2) ? wrow : xrow;
    float v[VPT][VW];
    float sum = 0.f;
#pragma unroll
    for (int u = 0; u < VPT; ++u) {
        int c = (lane_in_row + u * G) * VW;
        if (valid && !pad && c < C) {
            Vec q = __ldg(reinterpret_cast<const Vec*>(x + xrow * C + c));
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
                    *reinterpret_cast<Vec*>(s + xrow * C + c) = *reinterpret_cast<const Vec*>(packed);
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
            packed[k] = __float2half(pad ? 0.f : t);
        }
        *reinterpret_cast<Vec*>(y + yrow * C + c) = *reinterpret_cast<const Vec*>(packed);
    }
}
#define ADD_K(V) extern "C" __global__ void __launch_bounds__(256) window_norm8_v##V(const __half* x, const __half* r, \
    const float* w, const float* b, __half* s, __half* y, long long M, int C, float eps, int G, int H, int W, int ws, \
    int flags) { add_norm_impl<V, 8, uint4, false>(x, r, w, b, s, y, M, C, eps, G, H, W, ws, flags, 0); }
ADD_K(1)
ADD_K(2)
ADD_K(4)
ADD_K(8)
#undef ADD_K

#define ADD4_K(V) extern "C" __global__ void __launch_bounds__(256) window_norm4_v##V(const __half* x, const __half* r, \
    const float* w, const float* b, __half* s, __half* y, long long M, int C, float eps, int G, int H, int W, int ws, \
    int flags) { add_norm_impl<V, 4, uint2, false>(x, r, w, b, s, y, M, C, eps, G, H, W, ws, flags, 0); }
ADD4_K(1)
ADD4_K(2)
ADD4_K(4)
ADD4_K(8)
#undef ADD4_K

// The shifted-window layout (SHIFT above): the same kernels with a roll of `shift` tokens.
#define SHIFT_K(N, V, VW, VEC) extern "C" __global__ void __launch_bounds__(256) window_norm##N##s_v##V(const __half* x, \
    const __half* r, const float* w, const float* b, __half* s, __half* y, long long M, int C, float eps, int G, int H, \
    int W, int ws, int flags, int shift) { add_norm_impl<V, VW, VEC, true>(x, r, w, b, s, y, M, C, eps, G, H, W, ws, flags, shift); }
SHIFT_K(8, 1, 8, uint4)
SHIFT_K(8, 2, 8, uint4)
SHIFT_K(8, 4, 8, uint4)
SHIFT_K(8, 8, 8, uint4)
SHIFT_K(4, 1, 4, uint2)
SHIFT_K(4, 2, 4, uint2)
SHIFT_K(4, 4, 4, uint2)
SHIFT_K(4, 8, 4, uint2)
#undef SHIFT_K
