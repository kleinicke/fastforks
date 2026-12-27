#include <cuda_fp16.h>
#include <math_constants.h>
#include <stdint.h>

__device__ __forceinline__ float warp_sum(float x) {
    for (int d = 16; d > 0; d /= 2) {
        x += __shfl_down_sync(0xffffffff, x, d);
    }
    return x;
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
#pragma unroll  // the four quads in registers: a run-time index would put them on the stack
    for (int i = 0; i < 4; ++i)
        if (i < quads) q[i] = query[i * 32 + lane];
    float scale = rsqrtf(float(channels));
    for (int k = 0; k < side * side; ++k) {
        int yy = y + k / side - radius, xx = x + k % side - radius;
        if (yy < 0 || yy >= h || xx < 0 || xx >= w) continue;  // uniform across the warp
        const float4* row = reinterpret_cast<const float4*>(base1 + (int64_t(yy) * w + xx) * channels);
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i >= quads) break;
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

// Upstream's `SelfAttnPropagation` with `local_window_attn`: each pixel's query against the keys of its
// (2 radius + 1)^2 window, softmax(q . k / sqrt(C)), and the window's flow averaged with those weights. Upstream
// unfolds with zero padding, so a window position outside the map scores 0 and carries zero flow. Float32, one warp per
// pixel; q, k [B, H, W, C] (C % 128 == 0), flow / out [B, 2, H, W].
extern "C" __global__ void local_propagate(
    const float* q, const float* k, const float* flow, float* out, int h, int w, int channels, int radius
) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, batch = blockIdx.y;
    int pixel = blockIdx.x * kLocalWarps + warp;
    __shared__ float scores[kLocalWarps][kLocalMaxWindow];
    if (pixel >= h * w) return;
    int y = pixel / w, x = pixel % w, side = 2 * radius + 1, quads = channels / 128;
    const float* keys = k + int64_t(batch) * h * w * channels;
    float4 qv[4];
    const float4* query = reinterpret_cast<const float4*>(q + (int64_t(batch) * h * w + pixel) * channels);
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if (i < quads) qv[i] = query[i * 32 + lane];
    float norm = sqrtf(float(channels));
    for (int j = 0; j < side * side; ++j) {
        int yy = y + j / side - radius, xx = x + j % side - radius;
        float dot = 0.0f;
        if (yy >= 0 && yy < h && xx >= 0 && xx < w) {  // uniform across the warp
            const float4* row = reinterpret_cast<const float4*>(keys + (int64_t(yy) * w + xx) * channels);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (i >= quads) break;
                float4 v = row[i * 32 + lane];
                dot = fmaf(qv[i].x, v.x, dot);
                dot = fmaf(qv[i].y, v.y, dot);
                dot = fmaf(qv[i].z, v.z, dot);
                dot = fmaf(qv[i].w, v.w, dot);
            }
            for (int d = 16; d > 0; d /= 2) dot += __shfl_xor_sync(0xffffffff, dot, d);
        }
        if (!lane) scores[warp][j] = dot / norm;
    }
    __syncwarp();
    float peak = -CUDART_INF_F;
    for (int j = lane; j < side * side; j += 32) peak = fmaxf(peak, scores[warp][j]);
    for (int d = 16; d > 0; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    const float* fx = flow + int64_t(batch) * 2 * h * w;
    float sum = 0.0f, sx = 0.0f, sy = 0.0f;
    for (int j = lane; j < side * side; j += 32) {
        int yy = y + j / side - radius, xx = x + j % side - radius;
        float p = expf(scores[warp][j] - peak);
        sum += p;
        if (yy >= 0 && yy < h && xx >= 0 && xx < w) {
            sx = fmaf(p, fx[int64_t(yy) * w + xx], sx);
            sy = fmaf(p, fx[int64_t(h) * w + int64_t(yy) * w + xx], sy);
        }
    }
    sum = warp_sum(sum);
    sx = warp_sum(sx);
    sy = warp_sum(sy);
    if (!lane) {
        float* o = out + int64_t(batch) * 2 * h * w + pixel;
        o[0] = sx / sum;
        o[int64_t(h) * w] = sy / sum;
    }
}

// Upstream's feed-forward tail under autocast, `out = source + layer_norm(update.float())`, in one pass: the fp16
// update read once, fp32 statistics (two-pass, in registers), the fp32 residual read and the fp32 sum written.
// Torch runs it as a cast, a float32 LayerNorm and a float32 add (Orin 1080p: about 320 ms of 3.6 s).
// The rows start at row `first` of `source`; update [rows, C] fp16 (C % 8 == 0, C <= 8 * 32 * VPT), all contiguous.
// The sum also goes to `low` as fp16, both to row `order[i]` for row i of each image of `per` rows (order may be null):
// GMFlow's next layer reads the tokens in its own window order, in fp32 and in fp16.
// G threads per row (power of two <= 32), 8 channels a vector.
// Launch ceil(rows * G / 256) blocks of 256.
template <int VPT>
__device__ __forceinline__ void add_ln_impl(const __half* __restrict__ update, const float* __restrict__ w,
                                            const float* __restrict__ b, const float* __restrict__ source,
                                            float* __restrict__ out, __half* __restrict__ low,
                                            const int* __restrict__ order, long long first, long long rows, int per,
                                            int C, int G, float eps) {
    int lane_in_row = threadIdx.x % G;
    long long row = (blockIdx.x * (long long)blockDim.x + threadIdx.x) / G;
    bool valid = row < rows;
    float v[VPT][8];
    float s = 0.f;
#pragma unroll
    for (int u = 0; u < VPT; ++u) {
        int c = (lane_in_row + u * G) * 8;
        if (valid && c < C) {
            uint4 q = __ldg(reinterpret_cast<const uint4*>(update + row * C + c));
            const __half* hq = reinterpret_cast<const __half*>(&q);
#pragma unroll
            for (int k = 0; k < 8; ++k) { v[u][k] = __half2float(hq[k]); s += v[u][k]; }
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) v[u][k] = 0.f;
        }
    }
    for (int o = G / 2; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o, G);
    float mean = s / C, ss = 0.f;
#pragma unroll
    for (int u = 0; u < VPT; ++u) {
        int c = (lane_in_row + u * G) * 8;
        if (c < C)
#pragma unroll
            for (int k = 0; k < 8; ++k) { float d = v[u][k] - mean; ss += d * d; }
    }
    for (int o = G / 2; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o, G);
    float rstd = rsqrtf(ss / C + eps);
    if (!valid) return;
    const long long from = first + row, to = order ? from / per * per + order[from % per] : from;
#pragma unroll
    for (int u = 0; u < VPT; ++u) {
        int c = (lane_in_row + u * G) * 8;
        if (c >= C) continue;
#pragma unroll
        for (int k = 0; k < 8; k += 4) {
            float4 r = __ldg(reinterpret_cast<const float4*>(source + from * C + c + k));
            r.x += (v[u][k] - mean) * rstd * w[c + k] + b[c + k];
            r.y += (v[u][k + 1] - mean) * rstd * w[c + k + 1] + b[c + k + 1];
            r.z += (v[u][k + 2] - mean) * rstd * w[c + k + 2] + b[c + k + 2];
            r.w += (v[u][k + 3] - mean) * rstd * w[c + k + 3] + b[c + k + 3];
            *reinterpret_cast<float4*>(out + to * C + c + k) = r;
            __half2* h = reinterpret_cast<__half2*>(low + to * C + c + k);
            h[0] = __floats2half2_rn(r.x, r.y);
            h[1] = __floats2half2_rn(r.z, r.w);
        }
    }
}
#define ADD_LN_K(V)                                                                                                     \
    extern "C" __global__ void __launch_bounds__(256) add_ln_v##V(                                                      \
        const __half* update, const float* w, const float* b, const float* source, float* out, __half* low,             \
        const int* order, long long first, long long rows, int per, int C, int G, float eps) {                          \
        add_ln_impl<V>(update, w, b, source, out, low, order, first, rows, per, C, G, eps);                             \
    }
ADD_LN_K(1)
ADD_LN_K(2)
ADD_LN_K(4)
#undef ADD_LN_K
