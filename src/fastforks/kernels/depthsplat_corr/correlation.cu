#include <cuda_fp16.h>
#include <stdint.h>

// Where pixel (px, py) of the reference view, at a depth, lies in a neighbour's feature map. m: K_j [R | t] K_i^-1,
// 3 x 4, in pixels of the feature maps. False: no pixel of the map is near it.
__device__ __forceinline__ bool project(const float* m, float px, float py, float depth, int width, int height,
        float& x, float& y) {
    const float z = fmaxf((m[8] * px + m[9] * py + m[10]) * depth + m[11], 1e-3f);
    x = ((m[0] * px + m[1] * py + m[2]) * depth + m[3]) / z;
    y = ((m[4] * px + m[5] * py + m[6]) * depth + m[7]) / z;
    return x > -1.f && x < width && y > -1.f && y < height;
}

// Four consecutive channels
__device__ __forceinline__ float4 load4(const half* p) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
    const float2 b = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
    return make_float4(a.x, a.y, b.x, b.y);
}

// Bilinear taps with zeros outside the map
struct Taps {
    int at[4];
    float weight[4];
    __device__ __forceinline__ Taps(float x, float y, int width, int height) {
        const int x0 = __float2int_rd(x), y0 = __float2int_rd(y);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int dx = k & 1, dy = k >> 1, xx = x0 + dx, yy = y0 + dy;
            const bool inside = unsigned(xx) < unsigned(width) && unsigned(yy) < unsigned(height);
            at[k] = inside ? yy * width + xx : 0;
            weight[k] = inside ? (dx ? x - x0 : x0 + 1 - x) * (dy ? y - y0 : y0 + 1 - y) : 0.f;
        }
    }
};

// volume[i] += scale * value (first: =), i = ((view * pixels + pixel) * depths + depth): channels-last.
// depth: [views, depths, 1 or pixels]. A warp computes one entry, its lanes read consecutive channels.
extern "C" __global__ void plane_sweep(const half* ref, const half* target, const float* cameras, const float* depth,
        float* volume, int channels, int height, int width, int depths, int per_pixel, int first, float scale,
        int64_t count) {
    const int lane = threadIdx.x & 31, pixels = height * width;
    for (int64_t i = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32; i < count;
         i += int64_t(gridDim.x) * (blockDim.x / 32)) {
        const int d = i % depths, view = i / depths / pixels, p = i / depths % pixels;
        const float z = depth[per_pixel ? (int64_t(view) * depths + d) * pixels + p : view * depths + d];
        float x, y, dot = 0;
        if (project(cameras + view * 12, p % width, p / width, z, width, height, x, y)) {
            const Taps taps(x, y, width, height);
            const half* left = ref + (int64_t(view) * pixels + p) * channels;
            const half* right = target + int64_t(view) * pixels * channels;
            if (channels % 4 == 0) {
                for (int c = lane * 4; c < channels; c += 128) {
                    float4 sample = make_float4(0.f, 0.f, 0.f, 0.f);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float4 f = load4(right + int64_t(taps.at[k]) * channels + c);
                        sample.x = fmaf(taps.weight[k], f.x, sample.x);
                        sample.y = fmaf(taps.weight[k], f.y, sample.y);
                        sample.z = fmaf(taps.weight[k], f.z, sample.z);
                        sample.w = fmaf(taps.weight[k], f.w, sample.w);
                    }
                    const float4 l = load4(left + c);
                    dot = fmaf(l.x, sample.x, fmaf(l.y, sample.y, fmaf(l.z, sample.z, fmaf(l.w, sample.w, dot))));
                }
            } else {
                for (int c = lane; c < channels; c += 32) {
                    float sample = 0;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k)
                        sample = fmaf(taps.weight[k], __half2float(right[int64_t(taps.at[k]) * channels + c]), sample);
                    dot = fmaf(__half2float(left[c]), sample, dot);
                }
            }
        }
        for (int s = 16; s; s /= 2) dot += __shfl_down_sync(0xffffffffu, dot, s);
        if (!lane) volume[i] = dot * scale + (first ? 0.f : volume[i]);
    }
}

// plane_sweep from score maps: maps [views, rows, height * width] holds the dot products of the reference pixels
// start .. start + rows with every pixel of the neighbour. A thread interpolates one entry.
extern "C" __global__ void sweep_maps(const float* maps, const float* cameras, const float* depth, float* volume,
        int start, int rows, int height, int width, int depths, int per_pixel, int first, float scale, int64_t count) {
    const int pixels = height * width;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += int64_t(gridDim.x) * blockDim.x) {
        const int d = i % depths, view = i / depths / rows, row = i / depths % rows, p = start + row;
        const float z = depth[per_pixel ? (int64_t(view) * depths + d) * pixels + p : view * depths + d];
        float x, y, sum = 0;
        if (project(cameras + view * 12, p % width, p / width, z, width, height, x, y)) {
            const Taps taps(x, y, width, height);
            const float* map = maps + (int64_t(view) * rows + row) * pixels;
            #pragma unroll
            for (int k = 0; k < 4; ++k) sum = fmaf(taps.weight[k], map[taps.at[k]], sum);
        }
        float& out = volume[(int64_t(view) * pixels + p) * depths + d];
        out = sum * scale + (first ? 0.f : out);
    }
}
