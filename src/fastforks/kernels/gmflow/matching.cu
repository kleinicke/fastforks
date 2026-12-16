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
    for (int i = 0; i < quads; ++i) qv[i] = query[i * 32 + lane];
    float norm = sqrtf(float(channels));
    for (int j = 0; j < side * side; ++j) {
        int yy = y + j / side - radius, xx = x + j % side - radius;
        float dot = 0.0f;
        if (yy >= 0 && yy < h && xx >= 0 && xx < w) {  // uniform across the warp
            const float4* row = reinterpret_cast<const float4*>(keys + (int64_t(yy) * w + xx) * channels);
            for (int i = 0; i < quads; ++i) {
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
// update [rows, C] contiguous fp16 (C % 8 == 0, C <= 8 * 32 * VPT); source / out rows of `per` rows per batch,
// batches `bstride` elements apart, rows C apart. G threads per row (power of two <= 32), 8 channels a vector.
// Launch ceil(rows * G / 256) blocks of 256.
template <int VPT>
__device__ __forceinline__ void add_ln_impl(const __half* __restrict__ update, const float* __restrict__ w,
                                            const float* __restrict__ b, const float* __restrict__ source,
                                            float* __restrict__ out, long long rows, int C, int G, int per,
                                            long long bstride, float eps) {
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
    long long base = (row / per) * bstride + (row % per) * (long long)C;
#pragma unroll
    for (int u = 0; u < VPT; ++u) {
        int c = (lane_in_row + u * G) * 8;
        if (c >= C) continue;
#pragma unroll
        for (int k = 0; k < 8; k += 4) {
            float4 r = __ldg(reinterpret_cast<const float4*>(source + base + c + k));
            r.x += (v[u][k] - mean) * rstd * w[c + k] + b[c + k];
            r.y += (v[u][k + 1] - mean) * rstd * w[c + k + 1] + b[c + k + 1];
            r.z += (v[u][k + 2] - mean) * rstd * w[c + k + 2] + b[c + k + 2];
            r.w += (v[u][k + 3] - mean) * rstd * w[c + k + 3] + b[c + k + 3];
            *reinterpret_cast<float4*>(out + base + c + k) = r;
        }
    }
}
#define ADD_LN_K(V)                                                                                                     \
    extern "C" __global__ void __launch_bounds__(256) add_ln_v##V(const __half* update, const float* w, const float* b, \
        const float* source, float* out, long long rows, int C, int G, int per, long long bstride, float eps) {         \
        add_ln_impl<V>(update, w, b, source, out, rows, C, G, per, bstride, eps);                                       \
    }
ADD_LN_K(1)
ADD_LN_K(2)
ADD_LN_K(4)
#undef ADD_LN_K

// The refinement's SepConvGRU (upstream `reg_refine.SepConvGRU`) under fp16 autocast, channels last, with upstream's
// roundings: every op rounds to fp16 (the convs' bias adds included: cuDNN adds them as separate fp16 passes).
// `gru_zr`: z = sigmoid(zc + bz) to `z`, fp16(r h) with r = sigmoid(rc + br) into the [h | x] buffer `hx` (row stride
// `ld`). `gru_q`: h' = (1 - z) h + z tanh(qc + bq) to `out`, and into `hx` unless it is null. Maps [P, C], C % 8 == 0.
#define H8(v) reinterpret_cast<const __half*>(&(v))
__device__ __forceinline__ float gru_h(float v) { return __half2float(__float2half(v)); }

extern "C" __global__ void gru_zr(const __half* __restrict__ zc, const __half* __restrict__ rc, const __half* __restrict__ bz,
                                  const __half* __restrict__ br, const __half* __restrict__ h, __half* __restrict__ z,
                                  __half* __restrict__ hx, long long vectors, int C, int ld) {
    const int cv = C / 8;
    for (long long v = (long long)blockIdx.x * blockDim.x + threadIdx.x; v < vectors; v += (long long)gridDim.x * blockDim.x) {
        long long p = v / cv;
        int c0 = (int)(v - p * cv) * 8;
        long long i = p * C + c0;
        uint4 zv = *reinterpret_cast<const uint4*>(zc + i), rv = *reinterpret_cast<const uint4*>(rc + i);
        uint4 hv = *reinterpret_cast<const uint4*>(h + i);
        uint4 bzv = *reinterpret_cast<const uint4*>(bz + c0), brv = *reinterpret_cast<const uint4*>(br + c0);
        __align__(16) __half zo[8], ro[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float a = gru_h(__half2float(H8(zv)[k]) + __half2float(H8(bzv)[k]));
            float b = gru_h(__half2float(H8(rv)[k]) + __half2float(H8(brv)[k]));
            float zf = gru_h(1.f / (1.f + expf(-a)));
            float rf = gru_h(1.f / (1.f + expf(-b)));
            zo[k] = __float2half(zf);
            ro[k] = __float2half(rf * __half2float(H8(hv)[k]));
        }
        *reinterpret_cast<uint4*>(z + i) = *reinterpret_cast<const uint4*>(zo);
        *reinterpret_cast<uint4*>(hx + p * ld + c0) = *reinterpret_cast<const uint4*>(ro);
    }
}

extern "C" __global__ void gru_q(const __half* __restrict__ qc, const __half* __restrict__ bq, const __half* __restrict__ z,
                                 const __half* __restrict__ h, __half* __restrict__ out, __half* __restrict__ hx,
                                 long long vectors, int C, int ld) {
    const int cv = C / 8;
    for (long long v = (long long)blockIdx.x * blockDim.x + threadIdx.x; v < vectors; v += (long long)gridDim.x * blockDim.x) {
        long long p = v / cv;
        int c0 = (int)(v - p * cv) * 8;
        long long i = p * C + c0;
        uint4 qv = *reinterpret_cast<const uint4*>(qc + i), zv = *reinterpret_cast<const uint4*>(z + i);
        uint4 hv = *reinterpret_cast<const uint4*>(h + i), bv = *reinterpret_cast<const uint4*>(bq + c0);
        __align__(16) __half o[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float q = gru_h(tanhf(gru_h(__half2float(H8(qv)[k]) + __half2float(H8(bv)[k]))));
            float zf = __half2float(H8(zv)[k]), hf = __half2float(H8(hv)[k]);
            float keep = gru_h(gru_h(1.f - zf) * hf), take = gru_h(zf * q);
            o[k] = __float2half(keep + take);
        }
        *reinterpret_cast<uint4*>(out + i) = *reinterpret_cast<const uint4*>(o);
        if (hx) *reinterpret_cast<uint4*>(hx + p * ld + c0) = *reinterpret_cast<const uint4*>(o);
    }
}
