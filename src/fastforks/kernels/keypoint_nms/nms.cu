#include <stdint.h>

// Threshold first: most pixels never need to read their neighbours.
extern "C" __global__ void maxima(const float* image, bool* keep, int height, int width,
                                  int radius, float threshold, int64_t count) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += int64_t(gridDim.x) * blockDim.x) {
        const float value = image[i];
        bool peak = value > threshold;
        if (peak) {
            const int x = i % width, y = (i / width) % height;
            const float* plane = image + i - int64_t(y) * width - x;
            for (int row = max(0, y-radius); peak && row <= min(height-1, y+radius); ++row)
                for (int col = max(0, x-radius); col <= min(width-1, x+radius); ++col)
                    if (!(value >= plane[int64_t(row)*width+col])) { peak = false; break; }
        }
        keep[i] = peak;
    }
}

// Inference BatchNorm without affine parameters, then ReLU, in place: x = max((x - mean[c]) * invstd[c], 0), the
// rounding of PyTorch's batch_norm_transform_input_kernel. Four values per thread (plane % 4 == 0, 16-byte aligned).
extern "C" __global__ void bn_relu(float4* x, const float* mean, const float* invstd, int64_t plane, int channels,
                                   int64_t count) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += int64_t(gridDim.x) * blockDim.x) {
        const int c = int((i / plane) % channels);
        const float m = mean[c], s = invstd[c];
        float4 v = x[i];
        v.x = __fmul_rn(v.x - m, s); v.y = __fmul_rn(v.y - m, s);
        v.z = __fmul_rn(v.z - m, s); v.w = __fmul_rn(v.w - m, s);
        v.x = v.x < 0.f ? 0.f : v.x; v.y = v.y < 0.f ? 0.f : v.y;
        v.z = v.z < 0.f ? 0.f : v.z; v.w = v.w < 0.f ? 0.f : v.w;
        x[i] = v;
    }
}
