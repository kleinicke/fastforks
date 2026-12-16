#include <cuda_fp16.h>

// Convert an integer coordinate through the normalized FP32 grid used by align_corners=True.
__device__ float grid_coordinate(int pos, int size) {
    float normalized = __fmul_rn(float(pos), 2.f / (size - 1)) - 1.f;
    return ((normalized + 1.f) * .5f) * (size - 1);
}

__device__ float at(const half* features, int x, int y, int w, int h, int c) {
    if (x < 0 || x >= w || y < 0 || y >= h) return 0.f;
    return __half2float(features[(static_cast<long long>(y) * w + x) * c]);
}

// Eight channels of pixel (x, y) as floats, zeros outside the image (the bilinear zero padding of `at`).
__device__ __forceinline__ void load8(const half* features, int x, int y, int w, int h, int c, float* v) {
    if (x < 0 || x >= w || y < 0 || y >= h) {
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = 0.f;
        return;
    }
    uint4 raw = *reinterpret_cast<const uint4*>(features + (static_cast<long long>(y) * w + x) * c);
    const half2* p = reinterpret_cast<const half2*>(&raw);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f = __half22float2(p[k]);
        v[2 * k] = f.x;
        v[2 * k + 1] = f.y;
    }
}

__device__ __forceinline__ uint4 pack8(const float* v) {
    uint4 raw;
    half2* p = reinterpret_cast<half2*>(&raw);
#pragma unroll
    for (int k = 0; k < 4; ++k) p[k] = __floats2half2_rn(v[2 * k], v[2 * k + 1]);
    return raw;
}

// `weighted` with one thread per volume sample (pixel, disparity) and 16-byte loads and stores: channels % 8 == 0
// and 16-byte aligned tensors. The same per-channel float operations in the same order: bit-equal to `weighted`.
// The warp-per-pixel kernel wrote 2 bytes a thread and repeated the sampling math per channel (Orin 994x1482:
// 31.7 ms for a 142 MB volume).
extern "C" __global__ void weighted8(const half* features, const long long* disparity,
        const float* attention, half* output, int batches, int depth, int h, int w, int channels) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= w) return;
    long long stride = static_cast<long long>(h) * w * channels;
    for (int plane = blockIdx.z; plane < batches * depth; plane += gridDim.z) {
        int b = plane / depth;
        const half* right = features + (batches + b) * stride;
        for (int y = blockIdx.y; y < h; y += gridDim.y) {
            long long sample = (static_cast<long long>(plane) * h + y) * w + x;
            float a = attention[sample];
            float px = grid_coordinate(x - static_cast<int>(disparity[sample]), w);
            float py = grid_coordinate(y, h);
            int x0 = __float2int_rd(px), y0 = __float2int_rd(py);
            float dx = px - x0, dy = py - y0;
            float w00 = (1.f - dx) * (1.f - dy), w10 = dx * (1.f - dy), w01 = (1.f - dx) * dy, w11 = dx * dy;
            const half* left = features + b * stride + (static_cast<long long>(y) * w + x) * channels;
            uint4* out = reinterpret_cast<uint4*>(output + sample * (2 * channels));
            for (int c0 = 0; c0 < channels; c0 += 8) {
                float v[8], t[8];
                load8(left + c0, 0, 0, 1, 1, 0, v);
#pragma unroll
                for (int k = 0; k < 8; ++k) v[k] *= a;
                out[c0 / 8] = pack8(v);
                load8(right + c0, x0, y0, w, h, channels, v);
#pragma unroll
                for (int k = 0; k < 8; ++k) v[k] *= w00;
                load8(right + c0, x0 + 1, y0, w, h, channels, t);
#pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = fmaf(t[k], w10, v[k]);
                load8(right + c0, x0, y0 + 1, w, h, channels, t);
#pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = fmaf(t[k], w01, v[k]);
                load8(right + c0, x0 + 1, y0 + 1, w, h, channels, t);
#pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = fmaf(t[k], w11, v[k]) * a;
                out[(channels + c0) / 8] = pack8(v);
            }
        }
    }
}

extern "C" __global__ void weighted(const half* features, const long long* disparity,
        const float* attention, half* output, int batches, int depth, int h, int w, int channels) {
    // Each warp covers one pixel's 16 left and 16 right feature channels for the released checkpoints.
    int lane = threadIdx.x & 31;
    int x = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (x >= w) return;
    long long stride = static_cast<long long>(h) * w * channels;
    for (int plane = blockIdx.z; plane < batches * depth; plane += gridDim.z) {
        int b = plane / depth;
        for (int y = blockIdx.y; y < h; y += gridDim.y) {
            long long sample = (static_cast<long long>(plane) * h + y) * w + x;
            for (int channel = lane; channel < 2 * channels; channel += 32) {
                float value;
                if (channel < channels) {
                    value = __half2float(features[b * stride + (static_cast<long long>(y) * w + x) * channels + channel]);
                } else {
                    const half* right = features + (batches + b) * stride + channel - channels;
                    float px = grid_coordinate(x - static_cast<int>(disparity[sample]), w);
                    float py = grid_coordinate(y, h);
                    int x0 = __float2int_rd(px), y0 = __float2int_rd(py);
                    float dx = px - x0, dy = py - y0;
                    value = at(right, x0, y0, w, h, channels) * ((1.f - dx) * (1.f - dy));
                    value = fmaf(at(right, x0 + 1, y0, w, h, channels), dx * (1.f - dy), value);
                    value = fmaf(at(right, x0, y0 + 1, w, h, channels), (1.f - dx) * dy, value);
                    value = fmaf(at(right, x0 + 1, y0 + 1, w, h, channels), dx * dy, value);
                }
                output[sample * (2 * channels) + channel] = __float2half(value * attention[sample]);
            }
        }
    }
}
