#include <cuda_fp16.h>
#include <math_constants.h>
#include <stdint.h>

__device__ __forceinline__ float warp_sum(float x) {
    for (int d = 16; d > 0; d /= 2) {
        x += __shfl_down_sync(0xffffffff, x, d);
    }
    return x;
}

// One row of global matching. The second score pass reduces the two
// expected values directly and leaves no softmax tensor in device memory.
extern "C" __global__ void expectation2(
    const float* scores, const float2* values, float2* out, int rows, int columns, int out_stride
) {
    int row = blockIdx.x, batch = blockIdx.y;
    int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const float* score = scores + (int64_t(batch) * rows + row) * columns;
    const float2* value = values + int64_t(batch) * columns;
    __shared__ float scratch[3][32];
    float peak = -CUDART_INF_F;
    for (int j = tid; j < columns; j += blockDim.x) {
        peak = fmaxf(peak, score[j]);
    }
    for (int d = 16; d > 0; d /= 2) {
        peak = fmaxf(peak, __shfl_down_sync(0xffffffff, peak, d));
    }
    if (!lane) scratch[0][warp] = peak;
    __syncthreads();
    peak = -CUDART_INF_F;
    for (int w = 0; w < blockDim.x / 32; ++w) {
        peak = fmaxf(peak, scratch[0][w]);
    }
    __syncthreads();
    float sum = 0.0f, sx = 0.0f, sy = 0.0f;
    for (int j = tid; j < columns; j += blockDim.x) {
        float p = __expf(score[j] - peak);
        float2 v = value[j];
        sum += p;
        sx = fmaf(p, v.x, sx);
        sy = fmaf(p, v.y, sy);
    }
    sum = warp_sum(sum);
    sx = warp_sum(sx);
    sy = warp_sum(sy);
    if (!lane) {
        scratch[0][warp] = sum;
        scratch[1][warp] = sx;
        scratch[2][warp] = sy;
    }
    __syncthreads();
    if (!warp) {
        sum = lane < blockDim.x / 32 ? scratch[0][lane] : 0.0f;
        sx = lane < blockDim.x / 32 ? scratch[1][lane] : 0.0f;
        sy = lane < blockDim.x / 32 ? scratch[2][lane] : 0.0f;
        sum = warp_sum(sum);
        sx = warp_sum(sx);
        sy = warp_sum(sy);
        if (!lane) out[int64_t(batch) * out_stride + row] = make_float2(sx / sum, sy / sum);
    }
}

// Local matching (`local_correlation_softmax`, zeros padding): the flow of one pixel per warp. The window positions
// are integers, so the samples are rows of the second feature map: the (2R + 1)^2 dot products over C channels
// (float32, NHWC, C % 128 == 0, at most 512), divided by sqrt(C), outside positions dropped, softmax, expected
// position minus the pixel's own. No sampled-feature tensor is written (upstream: (2R + 1)^2 * C floats per pixel).
constexpr int kLocalWarps = 8;
constexpr int kLocalMaxWindow = 225;  // R <= 7

extern "C" __global__ void local_softmax(
    const float* f0, const float* f1, float* flow, int h, int w, int channels, int radius
) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, batch = blockIdx.y;
    int pixel = blockIdx.x * kLocalWarps + warp;
    __shared__ float scores[kLocalWarps][kLocalMaxWindow];
    if (pixel >= h * w) return;
    int y = pixel / w, x = pixel % w, side = 2 * radius + 1, quads = channels / 128;
    const float* base1 = f1 + int64_t(batch) * h * w * channels;
    float4 q[4];
    const float4* query = reinterpret_cast<const float4*>(f0 + (int64_t(batch) * h * w + pixel) * channels);
    for (int i = 0; i < quads; ++i) q[i] = query[i * 32 + lane];
    float scale = rsqrtf(float(channels));
    for (int k = 0; k < side * side; ++k) {
        int yy = y + k / side - radius, xx = x + k % side - radius;
        if (yy < 0 || yy >= h || xx < 0 || xx >= w) continue;  // uniform across the warp
        const float4* row = reinterpret_cast<const float4*>(base1 + (int64_t(yy) * w + xx) * channels);
        float dot = 0.0f;
        for (int i = 0; i < quads; ++i) {
            float4 v = row[i * 32 + lane];
            dot = fmaf(q[i].x, v.x, dot);
            dot = fmaf(q[i].y, v.y, dot);
            dot = fmaf(q[i].z, v.z, dot);
            dot = fmaf(q[i].w, v.w, dot);
        }
        for (int d = 16; d > 0; d /= 2) dot += __shfl_xor_sync(0xffffffff, dot, d);
        if (!lane) scores[warp][k] = dot * scale;
    }
    __syncwarp();
    float peak = -CUDART_INF_F;
    for (int k = lane; k < side * side; k += 32) {
        int yy = y + k / side - radius, xx = x + k % side - radius;
        if (yy >= 0 && yy < h && xx >= 0 && xx < w) peak = fmaxf(peak, scores[warp][k]);
    }
    for (int d = 16; d > 0; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    float sum = 0.0f, sx = 0.0f, sy = 0.0f;
    for (int k = lane; k < side * side; k += 32) {
        int yy = y + k / side - radius, xx = x + k % side - radius;
        if (yy < 0 || yy >= h || xx < 0 || xx >= w) continue;
        float p = expf(scores[warp][k] - peak);
        sum += p;
        sx = fmaf(p, float(xx), sx);
        sy = fmaf(p, float(yy), sy);
    }
    sum = warp_sum(sum);
    sx = warp_sum(sx);
    sy = warp_sum(sy);
    if (!lane) {
        float* out = flow + int64_t(batch) * 2 * h * w + pixel;
        out[0] = sx / sum - float(x);
        out[int64_t(h) * w] = sy / sum - float(y);
    }
}
