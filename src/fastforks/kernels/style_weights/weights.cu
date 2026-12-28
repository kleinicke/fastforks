#include <cuda_fp16.h>

// One block per output channel. The input and output filters are both OHWI.
// Demodulation reduces each scaled filter in fp32 before its single fp16 write.
extern "C" __global__ void style_weights(const half* weight, const half* style, half* output,
                                         int channels, int row, int demodulate, float epsilon, float gain) {
    const int tid = threadIdx.x;
    const long long base = (long long)blockIdx.x * row;
    __shared__ float sums[8];
    float factor = 1.f;
    if (demodulate) {
        float sum = 0.f;
        for (int i = tid; i < row; i += blockDim.x) {
            const float v = __half2float(weight[base + i]) * __half2float(style[i % channels]);
            sum += v * v;
        }
        for (int delta = 16; delta > 0; delta /= 2)
            sum += __shfl_down_sync(0xffffffff, sum, delta);
        if (tid % 32 == 0) sums[tid / 32] = sum;
        __syncthreads();
        if (tid < 32) {
            sum = tid < 8 ? sums[tid] : 0.f;
            for (int delta = 4; delta > 0; delta /= 2)
                sum += __shfl_down_sync(0xffffffff, sum, delta);
            if (tid == 0) sums[0] = rsqrtf(sum + epsilon);
        }
        __syncthreads();
        factor = sums[0];
    }
    for (int i = tid; i < row; i += blockDim.x) {
        const float v = __half2float(weight[base + i]) * __half2float(style[i % channels]);
        output[base + i] = __float2half_rn((v * factor) * gain);
    }
}

// x [H, W, C] in place: leaky(x + noise [H, W]), slope 0.2; then the second half of the channels times `scale` plus `shift`
// [H, W, C / 2], unless they are null. C a multiple of 16; a thread takes 8 channels at a time, `count` in all.
extern "C" __global__ void noise_act(half* __restrict__ x, const half* __restrict__ noise, const half* __restrict__ scale,
                                     const half* __restrict__ shift, int channels, int count) {
    const int width = channels / 8;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = (blockIdx.x * 4 + k) * blockDim.x + threadIdx.x;
        if (i >= count) return;
        const int pixel = i / width, chunk = i % width;
        const float n = __half2float(noise[pixel]);
        __align__(16) half v[8], s[8], t[8];
        *reinterpret_cast<uint4*>(v) = reinterpret_cast<const uint4*>(x)[i];
        const bool modulated = scale && chunk >= width / 2;
        if (modulated) {
            const int at = pixel * (width / 2) + chunk - width / 2;
            *reinterpret_cast<uint4*>(s) = reinterpret_cast<const uint4*>(scale)[at];
            *reinterpret_cast<uint4*>(t) = reinterpret_cast<const uint4*>(shift)[at];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float a = __half2float(v[j]) + n;
            a = a < 0.f ? a * 0.2f : a;
            if (modulated) a = a * __half2float(s[j]) + __half2float(t[j]);
            v[j] = __float2half_rn(a);
        }
        reinterpret_cast<uint4*>(x)[i] = *reinterpret_cast<const uint4*>(v);
    }
}
