// RoMa v2 kernels.
//
// Local correlation of the refiners without the sampled window tensor: for every pixel p of image A and every offset
// (dy, dx) of the (2R+1)^2 window, <f0[p], grid_sample(f1, warp[p] + offset)> / sqrt(C) (bilinear, zeros outside,
// align_corners = False), as upstream `local_correlation`. The window steps are exactly one pixel of f1, so all
// samples of a pixel share the bilinear weights: the kernel takes the (2R+2)^2 dot products of the integer window
// (fp32) and combines them with those weights. A corner outside f1 contributes zero, as grid_sample's zero padding.
// One warp per pixel: lane k holds channels k, k + 32, ... of f0 (coalesced loads); 32 window positions at a time are
// reduced with a butterfly reduce-scatter (31 shuffles per 32 sums), after which lane k holds position k.
// f0, f1: [B, H, W, C] fp32 contiguous; warp: [B, H, W, 2] fp32 (x, y normalised to [-1, 1]); out: [B, H, W, K] fp32
// with K = (2R+1)^2, channel j * (2R+1) + i = y offset j - R, x offset i - R (upstream's row-major window order).
//
// `refiner_input_*`: the same on fp16 maps (two channels per load, fp32 sums), written straight into a refiner's fp16
// input [B, H, W, D]: channels [0, C) = f0, [C, 2C) = f1 sampled at the warp (four pixels of the window), [at, at + K) =
// the window. `refiner_sample`: the first two only, for the refiners without a window.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float2 load_channels(const float* p) { return make_float2(__ldg(p), 0.f); }
__device__ __forceinline__ float2 load_channels(const __half* p) {
    return __half22float2(__ldg(reinterpret_cast<const __half2*>(p)));
}
__device__ __forceinline__ void store(float* p, float x) { *p = x; }
__device__ __forceinline__ void store(__half* p, float x) { *p = __float2half_rn(x); }

// grid_sample's unnormalisation (align_corners = False): pixel = ((g + 1) * size - 1) / 2, split into the pixel above
// left (x, y) and the weights of its right and lower neighbours; false: far outside or NaN, every sample is zero
__device__ __forceinline__ bool locate(const float* warp, int h, int w, int& x, int& y, float& wx, float& wy) {
    const float ix = ((warp[0] + 1.f) * w - 1.f) * 0.5f, iy = ((warp[1] + 1.f) * h - 1.f) * 0.5f;
    const bool finite = fabsf(ix) < 1e7f && fabsf(iy) < 1e7f;
    const float fx = finite ? floorf(ix) : 0.f, fy = finite ? floorf(iy) : 0.f;
    wx = ix - fx, wy = iy - fy;
    x = (int)fx, y = (int)fy;
    return finite;
}

// T = float: the window alone (D = K, at = 0). T = __half: a refiner's input; ROUND: f0 * scale is rounded to fp16
// before the products, as RoMa v1 divides its fp16 map.
template <int C, int R, bool ROUND, typename T>
__device__ __forceinline__ void local_corr_body(const T* __restrict__ f0, const T* __restrict__ f1,
                                                const float* __restrict__ warp, T* __restrict__ out, int b, int h,
                                                int w, int D, int at, float scale) {
    constexpr int P = sizeof(float) / sizeof(T), V = (C + 32 * P - 1) / (32 * P);  // V loads of P channels per lane
    constexpr int S = 2 * R + 2, N = S * S, SIDE = 2 * R + 1, NC = (N + 31) / 32;
    __shared__ float sd[8][NC * 32];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const long long hw = (long long)h * w;
    const long long p = (long long)blockIdx.x * (blockDim.x >> 5) + wid;
    if (p >= b * hw) return;  // whole warps
    T* o = out + p * D;
    float2 a[V], sampled[V];
#pragma unroll
    for (int k = 0; k < V; ++k) {
        const int c = P * (lane + 32 * k);
        a[k] = sampled[k] = make_float2(0.f, 0.f);
        if (c < C) {
            const float2 v = load_channels(f0 + p * C + c);
            if (P == 2) *reinterpret_cast<__half2*>(o + c) = __floats2half2_rn(v.x, v.y);
            a[k] = make_float2(v.x * scale, v.y * scale);
            if (ROUND) a[k] = __half22float2(__floats2half2_rn(a[k].x, a[k].y));
        }
    }
    const T* base = f1 + (p / hw) * hw * C;
    int x0, y0;
    float wx, wy;
    const bool finite = locate(warp + 2 * p, h, w, x0, y0, wx, wy);
    x0 -= R, y0 -= R;
    float* d = sd[wid];
#pragma unroll
    for (int ch = 0; ch < NC; ++ch) {
        float part[32];
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const int pos = ch * 32 + k, i = pos % S, j = pos / S;
            part[k] = 0.f;
            if (pos < N) {
                const int gx = x0 + i, gy = y0 + j;
                if (finite && gx >= 0 && gx < w && gy >= 0 && gy < h) {
                    const T* src = base + ((long long)gy * w + gx) * C + P * lane;
                    const bool corner = P == 2 && (i == R || i == R + 1) && (j == R || j == R + 1);
                    const float weight = (i == R ? 1.f - wx : wx) * (j == R ? 1.f - wy : wy);
                    float acc = 0.f;
#pragma unroll
                    for (int c = 0; c < V; ++c)
                        if (P * (lane + 32 * c) < C) {
                            const float2 v = load_channels(src + 32 * P * c);
                            acc = fmaf(a[c].x, v.x, acc);
                            if (P == 2) acc = fmaf(a[c].y, v.y, acc);
                            if (corner) {
                                sampled[c].x = fmaf(weight, v.x, sampled[c].x);
                                sampled[c].y = fmaf(weight, v.y, sampled[c].y);
                            }
                        }
                    part[k] = acc;
                }
            }
        }
#pragma unroll
        for (int s = 16; s >= 1; s >>= 1) {
            const bool up = (lane & s) != 0;
#pragma unroll
            for (int k = 0; k < s; ++k) {
                const float send = up ? part[k] : part[k + s];
                const float keep = up ? part[k + s] : part[k];
                part[k] = keep + __shfl_xor_sync(0xffffffffu, send, s);
            }
        }
        d[ch * 32 + lane] = part[0];
    }
    if (P == 2) {
#pragma unroll
        for (int k = 0; k < V; ++k) {
            const int c = P * (lane + 32 * k);
            if (c < C) *reinterpret_cast<__half2*>(o + C + c) = __floats2half2_rn(sampled[k].x, sampled[k].y);
        }
    }
    __syncwarp();
    for (int e = lane; e < SIDE * SIDE; e += 32) {
        const int j = e / SIDE, i = e % SIDE;  // y offset j - R, x offset i - R
        const float* q = d + j * S + i;
        store(o + at + e, (1.f - wy) * ((1.f - wx) * q[0] + wx * q[1]) + wy * ((1.f - wx) * q[S] + wx * q[S + 1]));
    }
}

// The two refiners with a local correlation: stride 4 (C = 192, radius 3) and stride 2 (C = 48, radius 1).
// blockDim = 256 (8 pixels per block).
extern "C" __global__ void __launch_bounds__(256)
    romav2_local_corr_c192_r3(const float* f0, const float* f1, const float* warp, float* out, int b, int h, int w,
                              float scale) {
    local_corr_body<192, 3, false>(f0, f1, warp, out, b, h, w, 49, 0, scale);
}
extern "C" __global__ void __launch_bounds__(256)
    romav2_local_corr_c48_r1(const float* f0, const float* f1, const float* warp, float* out, int b, int h, int w,
                             float scale) {
    local_corr_body<48, 1, false>(f0, f1, warp, out, b, h, w, 9, 0, scale);
}

// Original RoMa uses larger windows at strides 16, 8 and 4.
extern "C" __global__ void __launch_bounds__(256)
    roma_local_corr_c512_r7(const float* f0, const float* f1, const float* warp, float* out, int b, int h, int w,
                           float scale) {
    local_corr_body<512, 7, false>(f0, f1, warp, out, b, h, w, 225, 0, scale);
}
extern "C" __global__ void __launch_bounds__(256)
    roma_local_corr_c512_r3(const float* f0, const float* f1, const float* warp, float* out, int b, int h, int w,
                           float scale) {
    local_corr_body<512, 3, false>(f0, f1, warp, out, b, h, w, 49, 0, scale);
}
extern "C" __global__ void __launch_bounds__(256)
    roma_local_corr_c256_r2(const float* f0, const float* f1, const float* warp, float* out, int b, int h, int w,
                           float scale) {
    local_corr_body<256, 2, false>(f0, f1, warp, out, b, h, w, 25, 0, scale);
}

#define REFINER_INPUT(C, R, ROUND)                                                                                    \
    extern "C" __global__ void __launch_bounds__(256)                                                                 \
        refiner_input_c##C##_r##R(const __half* f0, const __half* f1, const float* warp, __half* out, int b, int h,   \
                                  int w, int D, int at, float scale) {                                                \
        local_corr_body<C, R, ROUND>(f0, f1, warp, out, b, h, w, D, at, scale);                                       \
    }
REFINER_INPUT(192, 3, false)  // RoMa v2
REFINER_INPUT(48, 1, false)
REFINER_INPUT(512, 7, true)  // RoMa v1
REFINER_INPUT(512, 3, true)
REFINER_INPUT(256, 2, true)

// blockDim = (C, pixels): one thread per channel. f0, f1: `s` channels from one pixel to the next.
extern "C" __global__ void __launch_bounds__(512)
    refiner_sample(const __half* __restrict__ f0, const __half* __restrict__ f1, const float* __restrict__ warp,
                   __half* __restrict__ out, int b, int h, int w, int s, int D) {
    const long long hw = (long long)h * w, p = (long long)blockIdx.x * blockDim.y + threadIdx.y;
    if (p >= b * hw) return;
    const int c = threadIdx.x;
    int x, y;
    float wx, wy, acc = 0.f;
    if (locate(warp + 2 * p, h, w, x, y, wx, wy)) {
        const __half* src = f1 + (p / hw) * hw * s + c;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int gx = x + (k & 1), gy = y + (k >> 1);
            const float weight = ((k & 1) ? wx : 1.f - wx) * ((k >> 1) ? wy : 1.f - wy);
            if (gx >= 0 && gx < w && gy >= 0 && gy < h)
                acc = fmaf(weight, __half2float(src[((long long)gy * w + gx) * s]), acc);
        }
    }
    __half* o = out + p * D + c;
    o[0] = f0[p * s + c];
    o[blockDim.x] = __float2half_rn(acc);
}
