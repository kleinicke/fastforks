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

// The `k` largest of a pixel's `depth` (<= 64) attention probabilities [N, depth, HW], indices ascending (one thread
// per pixel; an index is kept if fewer than `k` values beat it, equal values ranked by index): torch.topk + sort of
// the indices + gather in one pass.
extern "C" __global__ void topk_sorted(const float* __restrict__ prob, long long* __restrict__ ind,
                                       float* __restrict__ val, int n, int depth, int k, int hw) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    int bi = t / hw, p = t - bi * hw;
    const float* src = prob + static_cast<long long>(bi) * depth * hw + p;
    long long* oi = ind + static_cast<long long>(bi) * k * hw + p;
    float* ov = val + static_cast<long long>(bi) * k * hw + p;
    float v[64];
    for (int d = 0; d < depth; ++d) v[d] = src[static_cast<long long>(d) * hw];
    int o = 0;
    for (int i = 0; i < depth && o < k; ++i) {
        float x = v[i];
        int r = 0;
        for (int j = 0; j < depth; ++j) r += (v[j] > x) | ((v[j] == x) & (j < i));
        if (r < k) {
            oi[static_cast<long long>(o) * hw] = i;
            ov[static_cast<long long>(o) * hw] = x;
            ++o;
        }
    }
}

// upstream regression_topk(cost, samples, 2): the two largest costs of a pixel's `k` [N, k, HW] (fp16), their
// softmax, and the expected disparity of their sample indices; `pred` [N, HW] float32.
extern "C" __global__ void regress_top2(const half* __restrict__ cost, const long long* __restrict__ ind,
                                        float* __restrict__ pred, int n, int k, int hw) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    int bi = t / hw, p = t - bi * hw;
    const half* c = cost + static_cast<long long>(bi) * k * hw + p;
    const long long* s = ind + static_cast<long long>(bi) * k * hw + p;
    float m0 = -INFINITY, m1 = -INFINITY;
    int i0 = 0, i1 = 1;
    for (int d = 0; d < k; ++d) {
        float x = __half2float(c[static_cast<long long>(d) * hw]);
        if (x > m0) {
            m1 = m0, i1 = i0, m0 = x, i0 = d;
        } else if (x > m1) {
            m1 = x, i1 = d;
        }
    }
    float e = expf(m1 - m0), sum = 1.f + e;
    pred[t] = float(s[static_cast<long long>(i0) * hw]) * (1.f / sum) + float(s[static_cast<long long>(i1) * hw]) * (e / sum);
}

// upstream context_upsample(pred, softmax(logits, 1)) * 4: each full-resolution pixel's 9 superpixel logits
// (fp16, channels last [B, 4h, 4w, 9]) softmaxed and applied to the 3 x 3 low-resolution disparities around it
// (zero outside); `low` [B, h, w] and `out` [B, 4h, 4w] float32.
extern "C" __global__ void context_up(const half* __restrict__ logits, const float* __restrict__ low,
                                      float* __restrict__ out, int b, int h, int w) {
    int W = 4 * w, H = 4 * h;
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y, bi = blockIdx.z;
    if (x >= W) return;
    long long pix = (static_cast<long long>(bi) * H + y) * W + x;
    const half* l = logits + pix * 9;
    float v[9], m = -INFINITY;
#pragma unroll
    for (int c = 0; c < 9; ++c) {
        v[c] = __half2float(l[c]);
        m = fmaxf(m, v[c]);
    }
    float sum = 0.f;
#pragma unroll
    for (int c = 0; c < 9; ++c) {
        v[c] = expf(v[c] - m);
        sum += v[c];
    }
    int ly = y >> 2, lx = x >> 2;
    const float* base = low + static_cast<long long>(bi) * h * w;
    float acc = 0.f;
#pragma unroll
    for (int c = 0; c < 9; ++c) {
        int yy = ly + c / 3 - 1, xx = lx + c % 3 - 1;
        float d = (yy >= 0 && yy < h && xx >= 0 && xx < w) ? base[static_cast<long long>(yy) * w + xx] : 0.f;
        acc += (v[c] / sum) * d;
    }
    out[pix] = acc * 4.f;
}
