#include <stdint.h>

extern "C" __global__ void bgr_bytes(const float* src, uint8_t* dst, int64_t plane, int64_t count) {
    for (int64_t i = int64_t(blockIdx.x)*blockDim.x+threadIdx.x; i < count; i += int64_t(blockDim.x)*gridDim.x) {
        const int channel = (i / plane) % 3;
        dst[i] = uint8_t(fminf(255.f, fmaxf(0.f, nearbyintf(src[i + (2 - 2*channel)*plane] * 255.f))));
    }
}

// Depthwise KxK convolution (stride 1, zero pad K / 2, groups == channels) on NCHW fp16 maps, float32 accumulation.
// Block: one plane (n, c), an output tile of TH x 64 (TH = 8 * 4 rows), the input tile + halo and the K x K weights in
// shared memory; each thread computes 8 vertically adjacent outputs of one column (each input row read once per thread).
// PyTorch's generic depthwise kernel runs PP-OCRv6's 9x9 layers at ~0.5 TMAC/s; this one at the float32 FMA rate.
#include <cuda_fp16.h>
template <int K>
__device__ __forceinline__ void dw_nchw(const __half* __restrict__ x, const __half* __restrict__ w,
                                        const __half* __restrict__ bias, __half* __restrict__ out, int C, int H, int W) {
    constexpr int TW = 64, RT = 8, TH = 4 * RT, P = K / 2, IW = TW + K - 1, IH = TH + K - 1;
    __shared__ float tile[IH][IW + 1];
    __shared__ float wk[K * K];
    const int plane = blockIdx.z, c = plane % C;
    const int x0 = blockIdx.x * TW, y0 = blockIdx.y * TH;
    const __half* src = x + (long long)plane * H * W;
    for (int i = threadIdx.x; i < K * K; i += blockDim.x) wk[i] = __half2float(w[c * K * K + i]);
    for (int i = threadIdx.x; i < IH * IW; i += blockDim.x) {
        const int r = i / IW, q = i % IW, gy = y0 + r - P, gx = x0 + q - P;
        tile[r][q] = (gy >= 0 && gy < H && gx >= 0 && gx < W) ? __half2float(src[(long long)gy * W + gx]) : 0.f;
    }
    __syncthreads();
    const int tx = threadIdx.x % TW, ty = (threadIdx.x / TW) * RT;
    float wr[K * K];
#pragma unroll
    for (int i = 0; i < K * K; ++i) wr[i] = wk[i];
    float acc[RT];
    const float b = bias ? __half2float(bias[c]) : 0.f;
#pragma unroll
    for (int r = 0; r < RT; ++r) acc[r] = b;
#pragma unroll
    for (int ir = 0; ir < RT + K - 1; ++ir) {
        float v[K];
#pragma unroll
        for (int j = 0; j < K; ++j) v[j] = tile[ty + ir][tx + j];
#pragma unroll
        for (int r = 0; r < RT; ++r) {
            const int i = ir - r;
            if (i >= 0 && i < K) {
#pragma unroll
                for (int j = 0; j < K; ++j) acc[r] = fmaf(v[j], wr[i * K + j], acc[r]);
            }
        }
    }
    const int gx = x0 + tx;
    if (gx >= W) return;
    __half* dst = out + (long long)plane * H * W;
#pragma unroll
    for (int r = 0; r < RT; ++r) {
        const int gy = y0 + ty + r;
        if (gy < H) dst[(long long)gy * W + gx] = __float2half_rn(acc[r]);
    }
}
extern "C" __global__ void __launch_bounds__(256) dw_nchw_k9(const __half* x, const __half* w, const __half* bias,
                                                             __half* out, int C, int H, int W) {
    dw_nchw<9>(x, w, bias, out, C, H, W);
}
