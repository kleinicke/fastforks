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

// Eight channels at `p` (16-byte aligned) as floats.
__device__ __forceinline__ void unpack8(const half* p, float* v) {
    uint4 raw = *reinterpret_cast<const uint4*>(p);
    const half2* h = reinterpret_cast<const half2*>(&raw);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f = __half22float2(h[k]);
        v[2 * k] = f.x;
        v[2 * k + 1] = f.y;
    }
}

// Eight channels of pixel (x, y) as floats, zeros outside the image (the bilinear zero padding of `at`).
__device__ __forceinline__ void load8(const half* features, int x, int y, int w, int h, int c, float* v) {
    if (x < 0 || x >= w || y < 0 || y >= h) {
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = 0.f;
        return;
    }
    unpack8(features + (static_cast<long long>(y) * w + x) * c, v);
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

// Upstream build_gwc_volume_norm: out[b, d, y, x, g] = mean over the `n` channels of group g of the L2-normalized
// left[y, x] * right[y, x - d], 0 for x < d and for the padding groups. Channels-last fp16 features [B, H, W, g * n]
// (n a multiple of 8, at most NCM), float32 sums. A block takes NCX left pixels of a row and NCD disparities, so every
// normalized feature is read once per block; one thread per disparity and NCX / NCG pixels.
#define NCX 32
#define NCD 24
#define NCG 8
#define NCM 48
#define NCR (NCX + NCD - 1)
extern "C" __global__ void norm_corr(const half* __restrict__ left, const half* __restrict__ right,
                                     half* __restrict__ out, int batches, int depth, int h, int w, int groups, int n,
                                     int channels) {
    __shared__ float ls[NCX][NCM + 1], rs[NCR][NCM + 1];  // the last value: 1 / (norm + eps)
    int tiles = (w + NCX - 1) / NCX;
    int x0 = (blockIdx.x % tiles) * NCX, d0 = (blockIdx.x / tiles) * NCD;
    int y = blockIdx.y, b = blockIdx.z;
    int tid = threadIdx.x, dl = tid % NCD, xg = tid / NCD * (NCX / NCG), d = d0 + dl;
    int base = x0 - d0 - (NCD - 1);  // rs[j]: pixel base + j
    long long row = (static_cast<long long>(b) * h + y) * w;
    half* o = out + (((static_cast<long long>(b) * depth + d) * h + y) * w + x0 + xg) * channels;
    for (int p = 0; p < channels; p += 8) {
        float acc[NCX / NCG][8] = {};
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            int g = p + e;
            if (g >= groups) continue;
            if (tid < NCX + NCR) {
                bool is_left = tid < NCX;
                int px = is_left ? x0 + tid : base + tid - NCX;
                float* dst = is_left ? ls[tid] : rs[tid - NCX];
                bool inside = px >= 0 && px < w;
                const half* src = (is_left ? left : right) + (row + px) * (groups * n) + g * n;
                float sum = 0.f;
                for (int c = 0; c < n; c += 8) {
                    float v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    if (inside) unpack8(src + c, v);
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        dst[c + k] = v[k];
                        sum = fmaf(v[k], v[k], sum);
                    }
                }
                dst[NCM] = 1.f / (sqrtf(sum) + 1e-5f);
            }
            __syncthreads();
#pragma unroll
            for (int i = 0; i < NCX / NCG; ++i) {
                const float *l = ls[xg + i], *r = rs[xg + i - dl + NCD - 1];
                float sum = 0.f;
                for (int c = 0; c < n; c += 8) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) sum = fmaf(l[c + k], r[c + k], sum);
                }
                acc[i][e] = sum * l[NCM] * r[NCM] / n;
            }
            __syncthreads();
        }
#pragma unroll
        for (int i = 0; i < NCX / NCG; ++i) {
            if (d >= depth || x0 + xg + i >= w) continue;
            half* q = o + i * channels + p;
            if (channels % 8 == 0) {
                *reinterpret_cast<uint4*>(q) = pack8(acc[i]);
            } else {
                for (int e = 0; e < channels - p && e < 8; ++e) q[e] = __float2half(acc[i][e]);
            }
        }
    }
}

// volume[b, d, y, x, c] *= sigmoid(logits[b, y, x, c]) (channelAtt); with `weight` [channels, 9] first a depthwise
// 1 x 3 x 3 convolution (zero padding, not in place). Channels-last fp16, a thread per pixel and 8 channels.
extern "C" __global__ void gate(const half* __restrict__ logits, const half* volume, half* out,
                                const float* __restrict__ weight, int batches, int depth, int h, int w, int channels) {
    int t = blockIdx.x * blockDim.x + threadIdx.x, packs = channels / 8;
    int x = t / packs, c = t % packs * 8, y = blockIdx.y;
    if (x >= w) return;
    for (int plane = blockIdx.z; plane < batches * depth; plane += gridDim.z) {
        long long image = static_cast<long long>(h) * w * channels;
        float s[8], v[8];
        unpack8(logits + plane / depth * image + (static_cast<long long>(y) * w + x) * channels + c, s);
        const half* src = volume + plane * image + c;
        long long at = (static_cast<long long>(y) * w + x) * channels;
        if (weight == nullptr) {
            unpack8(src + at, v);
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = 0.f;
#pragma unroll
            for (int j = 0; j < 9; ++j) {
                int yy = y + j / 3 - 1, xx = x + j % 3 - 1;
                if (yy < 0 || yy >= h || xx < 0 || xx >= w) continue;
                float r[8];
                unpack8(src + (static_cast<long long>(yy) * w + xx) * channels, r);
#pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = fmaf(r[k], weight[(c + k) * 9 + j], v[k]);
            }
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] /= 1.f + expf(-s[k]);
        *reinterpret_cast<uint4*>(out + plane * image + at + c) = pack8(v);
    }
}

// Fast-ACVNet+'s correlation stem and its channelAtt: out[b, d, y, x, 0 .. 8) = sigmoid(logits[b, y, x]) * leaky(conv +
// shift) of the one-channel fp16 volume [B, D, H, W], the 3 x 3 x 3 weights [y, x, d, 8] scaled by the BatchNorm. A
// thread per pixel and CSD disparities, which share the weights and most of their inputs.
#define CSD 4
extern "C" __global__ void corr_stem(const half* __restrict__ volume, const float4* __restrict__ weight,
                                     const float* __restrict__ shift, const half* __restrict__ logits,
                                     half* __restrict__ out, int batches, int depth, int h, int w) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y, slabs = (depth + CSD - 1) / CSD;
    if (x >= w) return;
    int b = blockIdx.z / slabs, d0 = blockIdx.z % slabs * CSD;
    long long hw = static_cast<long long>(h) * w, at = static_cast<long long>(y) * w + x;
    const half* src = volume + b * depth * hw;
    float acc[CSD][8];
#pragma unroll
    for (int i = 0; i < CSD; ++i) {
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[i][c] = shift[c];
    }
#pragma unroll
    for (int j = 0; j < 9; ++j) {
        int yy = y + j / 3 - 1, xx = x + j % 3 - 1;
        if (yy < 0 || yy >= h || xx < 0 || xx >= w) continue;
        float v[CSD + 2];
#pragma unroll
        for (int i = 0; i < CSD + 2; ++i) {
            int d = d0 + i - 1;
            v[i] = d >= 0 && d < depth ? __half2float(src[d * hw + static_cast<long long>(yy) * w + xx]) : 0.f;
        }
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            float4 p = weight[(j * 3 + k) * 2], q = weight[(j * 3 + k) * 2 + 1];
            float t[8] = {p.x, p.y, p.z, p.w, q.x, q.y, q.z, q.w};
#pragma unroll
            for (int i = 0; i < CSD; ++i) {
#pragma unroll
                for (int c = 0; c < 8; ++c) acc[i][c] = fmaf(t[c], v[i + k], acc[i][c]);
            }
        }
    }
    float s[8];
    unpack8(logits + (b * hw + at) * 8, s);
#pragma unroll
    for (int c = 0; c < 8; ++c) s[c] = 1.f / (1.f + expf(-s[c]));
#pragma unroll
    for (int i = 0; i < CSD; ++i) {
        if (d0 + i >= depth) break;
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[i][c] *= acc[i][c] < 0.f ? .01f * s[c] : s[c];
        *reinterpret_cast<uint4*>(out + ((static_cast<long long>(b) * depth + d0 + i) * hw + at) * 8) = pack8(acc[i]);
    }
}

// Softmax of v[0 .. depth) in place.
__device__ __forceinline__ void softmax(float* v, int depth) {
    float m = -INFINITY, sum = 0.f;
    for (int d = 0; d < depth; ++d) m = fmaxf(m, v[d]);
    for (int d = 0; d < depth; ++d) sum += v[d] = expf(v[d] - m);
    for (int d = 0; d < depth; ++d) v[d] /= sum;
}

// The `k` largest of v[0 .. depth) (depth <= 64; equal values: the lower index first), written with ascending indices
// every `step` elements: torch.topk + sort of the indices + gather. Quickselect on a bit set of candidates.
__device__ __forceinline__ void topk(const float* v, int depth, int k, long long* ind, float* val, long long step) {
    unsigned long long all = depth == 64 ? ~0ull : (1ull << depth) - 1, open = all, kept = 0;
    for (int need = k, p = depth / 2; need > 0; p = (p + 37) & 63) {
        if (__popcll(open) == need) {
            kept |= open;
            break;
        }
        if (!(open >> p & 1)) continue;
        unsigned long long above = 0;
        for (int j = 0; j < depth; ++j) above |= static_cast<unsigned long long>((v[j] > v[p]) | ((v[j] == v[p]) & (j < p))) << j;
        above &= open;
        int count = __popcll(above);
        if (count >= need) {
            open = above;
        } else {
            above |= 1ull << p;
            kept |= above;
            open &= ~above;
            need -= count + 1;
        }
    }
    for (int d = 0, o = 0; d < depth; ++d) {
        if (kept >> d & 1) {
            ind[o * step] = d;
            val[o * step] = v[d];
            ++o;
        }
    }
}

// Softmax over the disparities of the fp16 costs [B, D, H, W] (any strides) and its `k` largest probabilities.
extern "C" __global__ void softmax_topk(const half* __restrict__ cost, long long* __restrict__ ind,
                                        float* __restrict__ val, int n, int depth, int k, int h, int w, long long sb,
                                        long long sd, long long sy, long long sx) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    int hw = h * w, b = t / hw, p = t - b * hw;
    const half* src = cost + b * sb + p / w * sy + p % w * sx;
    float v[64];
    for (int d = 0; d < depth; ++d) v[d] = __half2float(src[d * sd]);
    softmax(v, depth);
    long long at = static_cast<long long>(b) * k * hw + p;
    topk(v, depth, k, ind + at, val + at, hw);
}

// Fast-ACVNet's first look at the attention costs [B, D, h, w] (fp16, any strides): trilinearly upsampled to
// att[b, y, x, d] [B, H, W, depth] (float32), its softmax's mean disparity and sigmoid(beta + gamma * variance) as
// pred[b, y, x] (two floats).
extern "C" __global__ void attention_up(const half* __restrict__ cost, float* __restrict__ att,
                                        float2* __restrict__ pred, int D, int h, int w, int depth, int H, int W,
                                        long long sb, long long sd, long long sy, long long sx, float gamma, float beta) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y, b = blockIdx.z;
    if (x >= W) return;
    float fy = fmaxf((y + .5f) * (static_cast<float>(h) / H) - .5f, 0.f), fx = fmaxf((x + .5f) * (static_cast<float>(w) / W) - .5f, 0.f);
    int y0 = min(static_cast<int>(fy), h - 1), x0 = min(static_cast<int>(fx), w - 1);
    int y1 = min(y0 + 1, h - 1), x1 = min(x0 + 1, w - 1);
    fy -= y0, fx -= x0;
    const half* src = cost + b * sb;
    auto plane = [&](int i) {
        const half* p = src + i * sd;
        float a = __half2float(p[y0 * sy + x0 * sx]) * (1.f - fx) + __half2float(p[y0 * sy + x1 * sx]) * fx;
        float c = __half2float(p[y1 * sy + x0 * sx]) * (1.f - fx) + __half2float(p[y1 * sy + x1 * sx]) * fx;
        return a * (1.f - fy) + c * fy;
    };
    long long pix = (static_cast<long long>(b) * H + y) * W + x;
    float* o = att + pix * depth;
    float v[64], lo = plane(0), hi = plane(min(1, D - 1));
    for (int d = 0, at = 0; d < depth; ++d) {
        float f = fmaxf((d + .5f) * (static_cast<float>(D) / depth) - .5f, 0.f);
        int i = min(static_cast<int>(f), D - 1);
        while (at < i) {
            ++at;
            lo = hi;
            hi = plane(min(at + 1, D - 1));
        }
        o[d] = v[d] = lo * (1.f - (f - i)) + hi * (f - i);
    }
    softmax(v, depth);
    float mean = 0.f, var = 0.f;
    for (int d = 0; d < depth; ++d) mean = fmaf(v[d], float(d), mean);
    for (int d = 0; d < depth; ++d) var = fmaf(v[d], (d - mean) * (d - mean), var);
    pred[pix] = make_float2(mean, 1.f / (1.f + expf(-(beta + gamma * var))));
}

// Its second: the attention of a pixel is the mean of `att` at five pixels (upstream's `propagate`: itself and its
// diagonal neighbours, clamped to the image), weighted by the softmax of each one's sigmoid times the correlation of the
// pixel's left features with the right ones at that one's disparity (linear between columns, zero outside); then
// `softmax_topk` of it. Features: channels-last fp16 at a pixel pitch, `channels` a multiple of 8.
extern "C" __global__ void attention_topk(const float* __restrict__ att, const float2* __restrict__ pred,
                                          const half* __restrict__ left, const half* __restrict__ right,
                                          long long* __restrict__ ind, float* __restrict__ val, int depth, int k, int h,
                                          int w, int channels, int pitch) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y, b = blockIdx.z;
    if (x >= w) return;
    long long image = static_cast<long long>(b) * h * w, row = image + static_cast<long long>(y) * w;
    int nb[5], x0[5];
    float s[5], f[5], m = -INFINITY, sum = 0.f;
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        int dy = i == 0 || i == 4 ? -1 : i == 1 ? 0 : 1, dx = i == 0 || i == 3 ? -1 : i == 1 ? 0 : 1;
        nb[i] = min(max(y + dy, 0), h - 1) * w + min(max(x + dx, 0), w - 1);
        float px = x - pred[image + nb[i]].x;
        x0[i] = __float2int_rd(px);
        f[i] = px - x0[i];
        s[i] = 0.f;
    }
    for (int c = 0; c < channels; c += 8) {
        float l[8], r[8];
        unpack8(left + (row + x) * pitch + c, l);
#pragma unroll
        for (int i = 0; i < 5; ++i) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                int xx = x0[i] + j;
                if (xx < 0 || xx >= w) continue;
                unpack8(right + (row + xx) * pitch + c, r);
                float dot = 0.f;
#pragma unroll
                for (int e = 0; e < 8; ++e) dot = fmaf(l[e], r[e], dot);
                s[i] = fmaf(dot, j ? f[i] : 1.f - f[i], s[i]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        s[i] = s[i] / channels * pred[image + nb[i]].y;
        m = fmaxf(m, s[i]);
    }
#pragma unroll
    for (int i = 0; i < 5; ++i) sum += s[i] = expf(s[i] - m);
    float v[64];
    for (int d = 0; d < depth; ++d) {
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < 5; ++i) a = fmaf(att[(image + nb[i]) * depth + d], s[i] / sum, a);
        v[d] = a;
    }
    softmax(v, depth);
    long long at = static_cast<long long>(b) * k * h * w + static_cast<long long>(y) * w + x;
    topk(v, depth, k, ind + at, val + at, static_cast<long long>(h) * w);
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
