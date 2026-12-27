// LightGlue's packed matcher (fastforks.shared.lightglue.batched, float16 GEMM operands): the elementwise steps between
// its GEMMs in one pass each, in the bits of the PyTorch ops they replace.
#include <cuda_fp16.h>

// 4 consecutive inputs as float32 (float32 or float16 tensors; 16- / 8-byte aligned).
__device__ __forceinline__ void load4(const float* p, float* out) {
    const float4 v = *reinterpret_cast<const float4*>(p);
    out[0] = v.x;
    out[1] = v.y;
    out[2] = v.z;
    out[3] = v.w;
}
__device__ __forceinline__ void load4(const __half* p, float* out) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const __half* h = reinterpret_cast<const __half*>(&u);
#pragma unroll
    for (int e = 0; e < 4; ++e)
        out[e] = __half2float(h[e]);
}

// t * cos + rotate_half(t) * sin, each op rounded in float32 as PyTorch's eager ops (no fused multiply-add), then
// rounded to float16: pairs (t0, t1) -> (t0 c0 - t1 s0, t1 c1 + t0 s1).
__device__ __forceinline__ uint2 rope4(const float t[4], const float c[4], const float s[4]) {
    uint2 packed;
    __half* o = reinterpret_cast<__half*>(&packed);
#pragma unroll
    for (int e = 0; e < 4; e += 2) {
        o[e] = __float2half_rn(__fadd_rn(__fmul_rn(t[e], c[e]), __fmul_rn(-t[e + 1], s[e])));
        o[e + 1] = __float2half_rn(__fadd_rn(__fmul_rn(t[e + 1], c[e + 1]), __fmul_rn(t[e], s[e + 1])));
    }
    return packed;
}

// qkv [tokens, heads * 192] float32 (Wqkv's product without its bias, per head (64, 3) interleaved), bias
// [heads * 192], cos / sin [tokens, 64] float32 -> q, k, v [tokens * heads, 64] float16: qkv + bias (rounded as the
// GEMM's bias epilogue on its float32 accumulator), q, k rotated, v rounded. A half-warp a row (token, head); lane l
// holds elements 4 l ... 4 l + 3 of q, k and v (12 floats).
extern "C" __global__ void __launch_bounds__(128) qkv_rope64_f32(const float4* __restrict__ qkv,
    const float4* __restrict__ bias, const float4* __restrict__ cosine, const float4* __restrict__ sine,
    uint2* __restrict__ q, uint2* __restrict__ k, uint2* __restrict__ v, long long rows, int heads) {
    const int lane = threadIdx.x % 16;
    const long long row = blockIdx.x * (long long)(blockDim.x / 16) + threadIdx.x / 16;
    if (row >= rows)
        return;
    const float4* src = qkv + row * 48 + lane * 3;
    const float4* add = bias + (row % heads) * 48 + lane * 3;
    float4 raw[3] = {src[0], src[1], src[2]};
    const float4 b[3] = {add[0], add[1], add[2]};
    float* f = reinterpret_cast<float*>(raw);
    const float* fb = reinterpret_cast<const float*>(b);
#pragma unroll
    for (int e = 0; e < 12; ++e)
        f[e] = __fadd_rn(f[e], fb[e]);
    const long long token = row / heads;
    const float4 c4 = cosine[token * 16 + lane], s4 = sine[token * 16 + lane];
    float tq[4], tk[4];
    uint2 pv;
    __half* hv = reinterpret_cast<__half*>(&pv);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        tq[e] = f[3 * e];
        tk[e] = f[3 * e + 1];
        hv[e] = __float2half_rn(f[3 * e + 2]);
    }
    q[row * 16 + lane] = rope4(tq, &c4.x, &s4.x);
    k[row * 16 + lane] = rope4(tk, &c4.x, &s4.x);
    v[row * 16 + lane] = pv;
}

// SPDX-License-Identifier: BSD-3-Clause
// LayerNorm reduction order follows PyTorch aten/src/ATen/native/cuda/layer_norm_kernel.cu (vectorized kernel, as
// torch_ln): one block of 128 threads a row of 512 floats, thread t folds the 4-float vector t into a Welford state,
// then a shuffle-down tree per warp and the tree (w0 + w2, w1 + w3), then the pair. Output gamma * (rstd * (x - mean))
// + beta. PyTorch copyright and licence are reproduced in THIRD_PARTY_NOTICES.md. Here one warp does a row: lane l plays
// the four threads l + 32 j with their states side by side. float3 = mean, sum of squared deviations, count.
__device__ __forceinline__ float3 merge(float3 left, float3 right) {
    const float count = left.z + right.z;
    if (count == 0.f)
        return {0.f, 0.f, 0.f};
    const float inverse = 1.f / count;
    const float right_fraction = right.z * inverse;
    const float left_fraction = left.z * inverse;
    const float delta = left.x - right.x;
    return {right_fraction * right.x + left_fraction * left.x, right.y + left.y + delta * delta * right.z * left_fraction,
            count};
}

// PyTorch's exact GELU (`approximate="none"`) in float32.
__device__ __forceinline__ float gelu(float x) { return x * 0.5f * (1.f + erff(x * 0.70710678118654752440f)); }

// h [rows, 512] (the FFN's first product: float32 without its bias, or float16 from the fp16-accumulate GEMM with it)
// -> y [rows, 512] float16 = gelu(layer_norm(h + hbias, gamma, beta, eps)), each step in float32 as the bias epilogue,
// F.layer_norm and F.gelu on the float32 values, then rounded (LightGlue's FFN middle: Linear, LayerNorm, GELU, then
// the float16 GEMM). One warp a row.
template <typename In>
__device__ __forceinline__ void ln_gelu512(const In* __restrict__ h, const float4* __restrict__ hbias,
    const float4* __restrict__ gamma, const float4* __restrict__ beta, uint2* __restrict__ y, long long rows,
    float eps) {
    const int lane = threadIdx.x % 32;
    const long long row = blockIdx.x * (long long)(blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows)
        return;
    float4 v[4];
    float3 m[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        load4(h + (row * 128 + lane + 32 * j) * 4, &v[j].x);
        if (hbias != nullptr) {
            const float4 hb = hbias[lane + 32 * j];
            v[j] = {__fadd_rn(v[j].x, hb.x), __fadd_rn(v[j].y, hb.y), __fadd_rn(v[j].z, hb.z),
                    __fadd_rn(v[j].w, hb.w)};
        }
        m[j] = {0.f, 0.f, 0.f};
        const float* p = &v[j].x;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float value = p[e];
            const float delta = value - m[j].x;
            const float total = m[j].z + 1.f;
            const float mean = m[j].x + delta * (1.f / total);
            m[j] = {mean, m[j].y + delta * (value - mean), total};
        }
    }
#pragma unroll
    for (int distance = 16; distance > 0; distance /= 2)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float3 other{__shfl_down_sync(0xffffffffu, m[j].x, distance),
                               __shfl_down_sync(0xffffffffu, m[j].y, distance), m[j].z};
            m[j] = merge(m[j], other);
        }
    const float3 total = merge(merge(m[0], m[2]), merge(m[1], m[3]));  // lane 0 holds the row's moments
    const float mean = __shfl_sync(0xffffffffu, total.x, 0);
    const float rstd = rsqrtf(__fdiv_rn(__shfl_sync(0xffffffffu, total.y, 0), total.z) + eps);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = lane + 32 * j;
        const float4 g4 = gamma[i], b4 = beta[i];
        const float* x = &v[j].x;
        const float* g = &g4.x;
        const float* b = &b4.x;
        uint2 packed;
        __half* o = reinterpret_cast<__half*>(&packed);
#pragma unroll
        for (int e = 0; e < 4; ++e)
            o[e] = __float2half_rn(gelu(g[e] * (rstd * (x[e] - mean)) + b[e]));
        y[row * 128 + i] = packed;
    }
}

extern "C" __global__ void __launch_bounds__(128) ln_gelu512_f32(const float* __restrict__ h,
    const float4* __restrict__ hbias, const float4* __restrict__ gamma, const float4* __restrict__ beta,
    uint2* __restrict__ y, long long rows, float eps) {
    ln_gelu512(h, hbias, gamma, beta, y, rows, eps);
}

extern "C" __global__ void __launch_bounds__(128) ln_gelu512_f16(const __half* __restrict__ h,
    const float4* __restrict__ gamma, const float4* __restrict__ beta, uint2* __restrict__ y, long long rows,
    float eps) {
    ln_gelu512(h, static_cast<const float4*>(nullptr), gamma, beta, y, rows, eps);
}

// x [rows, C] float32 += y [rows, C] (float32 without its bias, or float16 from the fp16-accumulate GEMM with it) +
// ybias [C] (or none), rounded as the GEMM's bias epilogue and then the add; shadow [rows, 2 C] float16: its first C
// columns = x rounded (the residual stream and its float16 copy, the next GEMM's operand). vectors = C / 4; one thread
// a vector of 4.
template <typename In>
__device__ __forceinline__ void residual_shadow(float4* __restrict__ x, const In* __restrict__ y,
    const float4* __restrict__ ybias, uint2* __restrict__ shadow, long long rows, int vectors) {
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= rows * vectors)
        return;
    const long long row = i / vectors;
    const int col = (int)(i - row * vectors);
    float4 a = x[i];
    float4 b;
    load4(y + i * 4, &b.x);
    if (ybias != nullptr) {
        const float4 c = ybias[col];
        b = {__fadd_rn(b.x, c.x), __fadd_rn(b.y, c.y), __fadd_rn(b.z, c.z), __fadd_rn(b.w, c.w)};
    }
    a.x = __fadd_rn(a.x, b.x);
    a.y = __fadd_rn(a.y, b.y);
    a.z = __fadd_rn(a.z, b.z);
    a.w = __fadd_rn(a.w, b.w);
    x[i] = a;
    uint2 packed;
    __half* o = reinterpret_cast<__half*>(&packed);
    o[0] = __float2half_rn(a.x);
    o[1] = __float2half_rn(a.y);
    o[2] = __float2half_rn(a.z);
    o[3] = __float2half_rn(a.w);
    shadow[row * 2 * vectors + col] = packed;
}

extern "C" __global__ void __launch_bounds__(256) residual_shadow_f32(float4* __restrict__ x,
    const float* __restrict__ y, const float4* __restrict__ ybias, uint2* __restrict__ shadow, long long rows,
    int vectors) {
    residual_shadow(x, y, ybias, shadow, rows, vectors);
}

extern "C" __global__ void __launch_bounds__(256) residual_shadow_f16(float4* __restrict__ x,
    const __half* __restrict__ y, uint2* __restrict__ shadow, long long rows, int vectors) {
    residual_shadow(x, y, static_cast<const float4*>(nullptr), shadow, rows, vectors);
}

// Early stop and pruning after a layer, per segment (one side of a pair) in chunks of 256 tokens: grid (chunks,
// segments), 256 threads, a thread a token. logits [tokens, 2] float32: token confidence | matchability, the 2-column
// GEMM's output with its bias; cu [segments + 1] int32 segment starts; prune [segments] int32 (1: the segment is
// pruned at this layer). keep [tokens] uint8 = !prune || matchability > min_match || (early && confidence <=
// threshold); counts [segments, chunks, 2] int32 = the chunk's tokens with confidence < threshold and its kept tokens.
// The sigmoid as PyTorch's float32 kernel, 1 / (1 + exp(-x)); the comparisons in float32 as PyTorch's with a Python
// scalar.
extern "C" __global__ void __launch_bounds__(256) adapt_counts(const float2* __restrict__ logits,
    const int* __restrict__ cu, const int* __restrict__ prune, unsigned char* __restrict__ keep,
    int* __restrict__ counts, float threshold, float min_match, int early) {
    const int s = blockIdx.y, chunk = blockIdx.x;
    const int t = cu[s] + chunk * 256 + threadIdx.x;
    bool low = false, kept = false;
    if (t < cu[s + 1]) {
        const float2 l = logits[t];
        const float confidence = 1.0f / (1.0f + expf(-l.x));
        const float matchability = 1.0f / (1.0f + expf(-l.y));
        low = confidence < threshold;
        kept = !prune[s] || matchability > min_match || (early && confidence <= threshold);
        keep[t] = kept;
    }
    const int lows = __syncthreads_count(low), kepts = __syncthreads_count(kept);
    if (threadIdx.x == 0) {
        const int i = (s * gridDim.x + chunk) * 2;
        counts[i] = lows;
        counts[i + 1] = kepts;
    }
}

// The pruning's gather: the kept tokens of each going segment, in order, to their new rows (the grid and chunks of
// adapt_counts). keep [tokens] uint8; cu [segments + 1]; dst [segments, chunks] int32: the new row of the chunk's
// first kept token, -1 for a dropped segment. x [tokens, 256] float32 -> x2 and its float16 copy, the first 256
// columns of shadow2 [rows2, 512]; cs, sn [tokens, 64] float32 (cos, sin; sn null: one table in cs) and ind [tokens]
// int64 -> cs2, sn2, ind2.
extern "C" __global__ void __launch_bounds__(256) compact256_f32(const unsigned char* __restrict__ keep,
    const int* __restrict__ cu, const int* __restrict__ dst, const float4* __restrict__ x,
    const float4* __restrict__ cs, const float4* __restrict__ sn, const long long* __restrict__ ind,
    float4* __restrict__ x2, uint2* __restrict__ shadow2, float4* __restrict__ cs2, float4* __restrict__ sn2,
    long long* __restrict__ ind2) {
    __shared__ int warp_kept[8];
    __shared__ int rows[256];
    const int s = blockIdx.y, chunk = blockIdx.x;
    const int base = dst[s * gridDim.x + chunk];
    const int start = cu[s] + chunk * 256, end = cu[s + 1];
    if (base < 0 || start >= end)  // uniform over the block
        return;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const bool k = start + (int)threadIdx.x < end && keep[start + threadIdx.x];
    const unsigned ballot = __ballot_sync(0xffffffffu, k);
    if (lane == 0)
        warp_kept[warp] = __popc(ballot);
    __syncthreads();
    int before = base;
    for (int w = 0; w < warp; ++w)
        before += warp_kept[w];
    rows[threadIdx.x] = k ? before + __popc(ballot & ((1u << lane) - 1u)) : -1;
    __syncthreads();
    const int n = min(256, end - start);
    for (int i = warp; i < n; i += 8) {
        const long long r = rows[i], src = start + i;
        if (r < 0)
            continue;
#pragma unroll
        for (int j = lane; j < 64; j += 32) {
            const float4 v = x[src * 64 + j];
            x2[r * 64 + j] = v;
            uint2 packed;
            __half* o = reinterpret_cast<__half*>(&packed);
            o[0] = __float2half_rn(v.x);
            o[1] = __float2half_rn(v.y);
            o[2] = __float2half_rn(v.z);
            o[3] = __float2half_rn(v.w);
            shadow2[r * 128 + j] = packed;
        }
        if (lane < 16)
            cs2[r * 16 + lane] = cs[src * 16 + lane];
        else if (sn != nullptr)
            sn2[r * 16 + lane - 16] = sn[src * 16 + lane - 16];
        if (lane == 0)
            ind2[r] = ind[src];
    }
}

// torch.max's order: NaN first, then the larger value, ties to the lower index (`GreaterOrNan`); index -1 = no entry.
__device__ __forceinline__ bool takes(float v, int i, float best, int at) {
    if (i < 0)
        return false;
    if (at < 0)
        return true;
    if (isnan(v))
        return isnan(best) ? i < at : true;
    return v == best ? i < at : v > best;
}

// LightGlue's assignment scores after its two log-softmaxes (fastforks.shared.lightglue.assignment.buffered):
// s[i, j] = (z0[i] + z1[j]) + (rows[i, j] + cols[j, i]), each add rounded in float32 as the PyTorch ops; rows [m, n],
// cols [n, m]. Pass 1, a block a tile of 32 x 32 (block 32 x 8): the maximum and its first index per row over the
// tile's columns -> row_val / row_idx [m, tiles_x], per column over the tile's rows -> col_val / col_idx [tiles_y, n].
extern "C" __global__ void __launch_bounds__(256) assign_tiles(const float* __restrict__ rows,
    const float* __restrict__ cols, const float* __restrict__ z0, const float* __restrict__ z1,
    float* __restrict__ row_val, int* __restrict__ row_idx, float* __restrict__ col_val, int* __restrict__ col_idx,
    int m, int n) {
    __shared__ float tile[32][33];  // tile[di][dj] = cols[j0 + dj, i0 + di]
    __shared__ float cv[8][32];
    __shared__ int ci[8][32];
    const int lane = threadIdx.x, ty = threadIdx.y;
    const int j0 = blockIdx.x * 32, i0 = blockIdx.y * 32;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int j = j0 + ty + 8 * k, i = i0 + lane;
        tile[lane][ty + 8 * k] = (j < n && i < m) ? cols[(long long)j * m + i] : 0.0f;
    }
    __syncthreads();
    const int j = j0 + lane;
    const float zj = j < n ? z1[j] : 0.0f;
    float cbest = 0.0f;
    int cat = -1;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = i0 + ty + 8 * k;
        float v = 0.0f;
        int at = -1;
        if (i < m && j < n) {
            v = __fadd_rn(__fadd_rn(z0[i], zj), __fadd_rn(rows[(long long)i * n + j], tile[ty + 8 * k][lane]));
            at = j;
            if (takes(v, i, cbest, cat)) {
                cbest = v;
                cat = i;
            }
        }
#pragma unroll
        for (int off = 16; off; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, off);
            const int oat = __shfl_xor_sync(0xffffffffu, at, off);
            if (takes(ov, oat, v, at)) {
                v = ov;
                at = oat;
            }
        }
        if (lane == 0 && i < m) {
            row_val[(long long)i * gridDim.x + blockIdx.x] = v;
            row_idx[(long long)i * gridDim.x + blockIdx.x] = at;
        }
    }
    cv[ty][lane] = cbest;
    ci[ty][lane] = cat;
    __syncthreads();
    if (ty == 0 && j < n) {
        for (int t = 1; t < 8; ++t)
            if (takes(cv[t][lane], ci[t][lane], cbest, cat)) {
                cbest = cv[t][lane];
                cat = ci[t][lane];
            }
        col_val[(long long)blockIdx.y * n + j] = cbest;
        col_idx[(long long)blockIdx.y * n + j] = cat;
    }
}

// Pass 2: each column's first argmax over the tiles -> m1 [n] int32.
extern "C" __global__ void __launch_bounds__(256) assign_cols(const float* __restrict__ col_val,
    const int* __restrict__ col_idx, int* __restrict__ m1, int tiles, int n) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n)
        return;
    float best = 0.0f;
    int at = -1;
    for (int t = 0; t < tiles; ++t)
        if (takes(col_val[(long long)t * n + j], col_idx[(long long)t * n + j], best, at)) {
            best = col_val[(long long)t * n + j];
            at = col_idx[(long long)t * n + j];
        }
    m1[j] = at;
}

// Pass 3, upstream filter_matches for side 0: each row's maximum and first argmax m0 [m] (int64) over the tiles;
// mutual = m1[m0] == i; score [m] = mutual ? exp(max) : 0; valid [m] (uint8) = mutual && score > threshold.
extern "C" __global__ void __launch_bounds__(256) assign_rows(const float* __restrict__ row_val,
    const int* __restrict__ row_idx, const int* __restrict__ m1, long long* __restrict__ m0,
    float* __restrict__ score, unsigned char* __restrict__ valid, int tiles, int m, float threshold) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m)
        return;
    float best = 0.0f;
    int at = -1;
    for (int t = 0; t < tiles; ++t)
        if (takes(row_val[(long long)i * tiles + t], row_idx[(long long)i * tiles + t], best, at)) {
            best = row_val[(long long)i * tiles + t];
            at = row_idx[(long long)i * tiles + t];
        }
    const bool mutual = m1[at] == i;
    const float s = mutual ? expf(best) : 0.0f;
    m0[i] = at;
    score[i] = s;
    valid[i] = mutual && s > threshold;
}
