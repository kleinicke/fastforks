#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

// One lane per value channel. All channels of a head share offsets and attention weights.
extern "C" __global__ void deform_sample(const half* value, const int64_t* shapes, const int64_t* start,
    const half* locations, const half* weights, half* out, int length, int queries, int heads,
    int channels, int levels, int points, int64_t count) {
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < count; i += (int64_t)blockDim.x * gridDim.x) {
        int64_t row = i / channels;
        int head = row % heads, batch = row / heads / queries, channel = i % channels;
        half total = __float2half(0.f);
        for (int l = 0; l < levels; ++l) {
            int h = shapes[2*l], w = shapes[2*l+1];
            float accum = 0.f;
            for (int p = 0; p < points; ++p) {
                int64_t k = (row*levels+l)*points+p;
                half2 uv = reinterpret_cast<const half2*>(locations)[k];
                half2 grid = __hsub2(__hmul2(uv, __float2half2_rn(2.f)), __float2half2_rn(1.f));
                float x = ((__low2float(grid)+1.f)*w-1.f)*0.5f, y = ((__high2float(grid)+1.f)*h-1.f)*0.5f;
                if (!(x>-1.f && x<w && y>-1.f && y<h)) continue;
                int left = __float2int_rd(x), top = __float2int_rd(y);
                float dx=x-left, dy=y-top, sample=0.f;
                #pragma unroll
                for (int iy=0; iy<2; ++iy) {
                    #pragma unroll
                    for (int ix=0; ix<2; ++ix) {
                        int yy=top+iy, xx=left+ix;
                        if (xx>=0 && xx<w && yy>=0 && yy<h) {
                            int64_t token = batch*(int64_t)length + start[l] + yy*w + xx;
                            sample += (ix?dx:1.f-dx)*(iy?dy:1.f-dy)*__half2float(value[(token*heads+head)*channels+channel]);
                        }
                    }
                }
                accum += __half2float(__hmul(__float2half_rn(sample),weights[k]));
            }
            total = __hadd(total,__float2half_rn(accum));
        }
        out[i]=total;
    }
}

// deform_sample with 8 channels per lane (one 16-byte load per corner, 32-bit indices): the same operations per channel,
// bit-identical. 2.2-3.3x faster on the Orin Nano (Grounding DINO's encoder layer 26.4 -> 7.9 ms). Needs channels % 8
// == 0, 16-byte aligned value / out, at most 8 levels and indices below 2^30 (`sample` checks).
// With `reference` [batch, queries, levels, 2], `locations` are offsets from it in pixels of their level: the position
// reference + offset / size is rounded to half after both operations, as in two float16 passes.
template <bool OFFSETS>
__device__ __forceinline__ void deform_sample8_impl(const half* value, const int64_t* shapes, const int64_t* start,
    const half* locations, const half* reference, const half* weights, half* out, int length, int queries, int heads,
    int channels, int levels, int points, int64_t count) {
    constexpr int V = 8, V2 = V / 2;
    struct alignas(16) Vec { half2 h[V2]; };
    const int groups = channels / V, n = (int)(count / V);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        int row = i / groups, grp = i - row * groups;
        int head = row % heads, batch = row / heads / queries;
        const Vec* vv = reinterpret_cast<const Vec*>(value) + head * groups + grp;
        half total[V];
        #pragma unroll
        for (int c = 0; c < V; ++c) total[c] = __float2half(0.f);
        for (int l = 0; l < levels; ++l) {
            int h = shapes[2*l], w = shapes[2*l+1];
            half2 ref = OFFSETS ? reinterpret_cast<const half2*>(reference)[(row/heads)*levels+l] : half2{};
            int64_t token0 = batch*(int64_t)length + start[l];
            float accum[V];
            #pragma unroll
            for (int c = 0; c < V; ++c) accum[c] = 0.f;
            for (int p = 0; p < points; ++p) {
                int k = (row*levels+l)*points+p;
                half2 uv = reinterpret_cast<const half2*>(locations)[k];
                if (OFFSETS) uv = __hadd2(ref, __floats2half2_rn(__low2float(uv)/w, __high2float(uv)/h));
                half2 grid = __hsub2(__hmul2(uv, __float2half2_rn(2.f)), __float2half2_rn(1.f));
                float x = ((__low2float(grid)+1.f)*w-1.f)*0.5f, y = ((__high2float(grid)+1.f)*h-1.f)*0.5f;
                if (!(x>-1.f && x<w && y>-1.f && y<h)) continue;
                int left = __float2int_rd(x), top = __float2int_rd(y);
                float dx=x-left, dy=y-top, s[V];
                #pragma unroll
                for (int c = 0; c < V; ++c) s[c] = 0.f;
                #pragma unroll
                for (int iy=0; iy<2; ++iy) {
                    #pragma unroll
                    for (int ix=0; ix<2; ++ix) {
                        int yy=top+iy, xx=left+ix;
                        if (xx>=0 && xx<w && yy>=0 && yy<h) {
                            int64_t token = token0 + yy*w + xx;
                            float cw = (ix?dx:1.f-dx)*(iy?dy:1.f-dy);
                            Vec v = vv[token*heads*groups];
                            #pragma unroll
                            for (int c = 0; c < V2; ++c) {
                                float2 f = __half22float2(v.h[c]);
                                s[2*c] += cw*f.x; s[2*c+1] += cw*f.y;
                            }
                        }
                    }
                }
                half wk = weights[k];
                #pragma unroll
                for (int c = 0; c < V; ++c) accum[c] += __half2float(__hmul(__float2half_rn(s[c]),wk));
            }
            #pragma unroll
            for (int c = 0; c < V; ++c) total[c] = __hadd(total[c],__float2half_rn(accum[c]));
        }
        Vec o;
        #pragma unroll
        for (int c = 0; c < V2; ++c) o.h[c] = __halves2half2(total[2*c], total[2*c+1]);
        reinterpret_cast<Vec*>(out)[i] = o;
    }
}

extern "C" __global__ void deform_sample8(const half* value, const int64_t* shapes, const int64_t* start,
    const half* locations, const half* weights, half* out, int length, int queries, int heads,
    int channels, int levels, int points, int64_t count) {
    deform_sample8_impl<false>(value, shapes, start, locations, nullptr, weights, out, length, queries, heads,
        channels, levels, points, count);
}

extern "C" __global__ void deform_sample8_offsets(const half* value, const int64_t* shapes, const int64_t* start,
    const half* offsets, const half* reference, const half* weights, half* out, int length, int queries, int heads,
    int channels, int levels, int points, int64_t count) {
    deform_sample8_impl<true>(value, shapes, start, offsets, reference, weights, out, length, queries, heads,
        channels, levels, points, count);
}

// Grounding DINO fusion layer (image <-> text attention) from one fp16 logits matrix s [bh, rows (image tokens),
// cols (text tokens, padded to a multiple of 8, <= 256)]. Image queries softmax each row over the text tokens;
// text queries softmax each column over the image tokens. Both in float from the fp16 logits, as torch's softmax
// over upstream's float16 logits. Masks are bool, True = padding: tmask [b, cols], vmask [b, rows].

// Column (text query) softmax statistics, one block per (chunk of 256 rows, bh), one lane per column pair:
// partial running max / sum of exp over the chunk's unmasked rows -> part [bh, chunks, cols] float2.
extern "C" __global__ void fusion_col_stats(const half* s, const bool* vmask, float2* part, int rows, int cols,
    int heads) {
    const int bh = blockIdx.y, b = bh / heads, chunk = blockIdx.x, c2 = threadIdx.x, pairs = cols >> 1;
    if (c2 >= pairs) return;
    const half2* row = reinterpret_cast<const half2*>(s + (int64_t)bh * rows * cols) + c2;
    float m0 = -INFINITY, m1 = -INFINITY, s0 = 0.f, s1 = 0.f;
    const int end = min(rows, (chunk + 1) * 256);
    for (int r = chunk * 256; r < end; ++r) {
        if (vmask[(int64_t)b * rows + r]) continue;
        float2 x = __half22float2(row[(int64_t)r * pairs]);
        if (x.x > m0) { s0 = s0 * expf(m0 - x.x) + 1.f; m0 = x.x; } else s0 += expf(x.x - m0);
        if (x.y > m1) { s1 = s1 * expf(m1 - x.y) + 1.f; m1 = x.y; } else s1 += expf(x.y - m1);
    }
    float2* out = part + ((int64_t)bh * gridDim.x + chunk) * cols + 2 * c2;
    out[0] = make_float2(m0, s0);
    out[1] = make_float2(m1, s1);
}

// One warp per row: the row softmax over the unmasked text tokens, written over s, and the column probabilities
// pt = exp(s - lse[column]) (0 on masked image rows) for the text queries. lse [bh, cols] float.
extern "C" __global__ void fusion_probs(half* s, half* pt, const float* lse, const bool* tmask, const bool* vmask,
    int rows, int cols, int heads, int total_rows) {
    const int lane = threadIdx.x & 31, row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= total_rows) return;
    const int bh = row / rows, r = row - bh * rows, b = bh / heads, pairs = cols >> 1;
    half2* sr = reinterpret_cast<half2*>(s + (int64_t)row * cols);
    half2* pr = reinterpret_cast<half2*>(pt + (int64_t)row * cols);
    const float2* l2 = reinterpret_cast<const float2*>(lse + (int64_t)bh * cols);
    const bool* tm = tmask + (int64_t)b * cols;
    const bool vm = vmask[(int64_t)b * rows + r];
    float2 x[4];
    float mx = -INFINITY;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int c2 = lane + 32 * j;
        x[j] = make_float2(-INFINITY, -INFINITY);
        if (c2 < pairs) {
            float2 v = __half22float2(sr[c2]);
            float2 l = l2[c2];
            pr[c2] = vm ? __float2half2_rn(0.f) : __floats2half2_rn(expf(v.x - l.x), expf(v.y - l.y));
            x[j] = make_float2(tm[2 * c2] ? -INFINITY : v.x, tm[2 * c2 + 1] ? -INFINITY : v.y);
            mx = fmaxf(mx, fmaxf(x[j].x, x[j].y));
        }
    }
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[j].x = expf(x[j].x - mx); x[j].y = expf(x[j].y - mx);
        if (lane + 32 * j < pairs) sum += x[j].x + x[j].y;
    }
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
    const float inv = 1.f / sum;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int c2 = lane + 32 * j;
        if (c2 < pairs) sr[c2] = __floats2half2_rn(x[j].x * inv, x[j].y * inv);
    }
}
