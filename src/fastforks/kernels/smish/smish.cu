#include <cuda_fp16.h>
#include <stdint.h>

// Smish in fp16 with the rounding boundaries of the fp16 modules: s = sigmoid(x), 1 + s, log, tanh and the product
// each rounded to fp16. 1 + s is one of the 1025 fp16 values in [1, 2], so tanh(log(1 + s)) comes from a table that
// `smish_table` fills once per module with the same functions (bit-identical to computing it per element).
__device__ half smish_tanh_log[1025];

extern "C" __global__ void smish_table() {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j > 1024) return;
    const half v = __float2half_rn(1.f + float(j) / 1024.f);  // exact
    const half logarithm = __float2half_rn(logf(__half2float(v)));
    smish_tanh_log[j] = __float2half_rn(tanhf(__half2float(logarithm)));
}

// `table`: smish_tanh_log or a shared-memory copy of it.
__device__ __forceinline__ half smish_t(const half x, const half* table) {
    const half s = __float2half_rn(1.f / (1.f + expf(-__half2float(x))));
    const unsigned short v = __half_as_ushort(__hadd(__float2half(1.f), s));
    return __hmul(x, table[v == 0x4000 ? 1024 : (v & 0x3ff)]);
}

__device__ __forceinline__ half smish_h(const half x) { return smish_t(x, smish_tanh_log); }

extern "C" __global__ void smish(const half* input, half* output, int64_t count) {
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < count; i += (int64_t)blockDim.x * gridDim.x)
        output[i] = smish_h(input[i]);
}

// The bias adds of bias-free convs (channels-last, `c` channels) fused with what follows them, rounded as the fp16
// modules: v = a + a_bias; if b: v += b + b_bias; then mode 0: v, 1: smish(v), 2: v * 0.5. Null biases / b skip.
// In place (out = a) is allowed. Eight channels per item (16-byte accesses) when c % 8 == 0 or c == 1 (one bias).
__device__ __forceinline__ half bias_act1(half v, const half* a_bias, half u, const half* b, const half* b_bias,
                                          int ch, int mode) {
    if (a_bias) v = __hadd(v, a_bias[ch]);
    if (b) v = __hadd(v, b_bias ? __hadd(u, b_bias[ch]) : u);
    return mode == 1 ? smish_h(v) : mode == 2 ? __hmul(v, __float2half(0.5f)) : v;
}

extern "C" __global__ void bias_act(const half* a, const half* a_bias, const half* b, const half* b_bias, half* out,
                                    int c, int mode, int64_t count) {
    const int64_t stride = (int64_t)blockDim.x * gridDim.x;
    int64_t start = 0;
    if (c % 8 == 0 || c == 1) {
        const int64_t n8 = count / 8;
        for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n8; i += stride) {
            const int ch = c == 1 ? 0 : int((i * 8) % c);
            uint4 va = reinterpret_cast<const uint4*>(a)[i], vb = va;
            if (b) vb = reinterpret_cast<const uint4*>(b)[i];
            half* ha = reinterpret_cast<half*>(&va);
            const half* hb = reinterpret_cast<const half*>(&vb);
#pragma unroll
            for (int j = 0; j < 8; ++j) ha[j] = bias_act1(ha[j], a_bias, hb[j], b, b_bias, c == 1 ? 0 : ch + j, mode);
            reinterpret_cast<uint4*>(out)[i] = va;
        }
        start = n8 * 8;
    }
    for (int64_t i = start + blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < count; i += stride)
        out[i] = bias_act1(a[i], a_bias, b ? b[i] : a[i], b, b_bias, int(i % c), mode);
}

// TED's max pool (3 x 3, stride 2, padding 1) of `x` [B, h, w, c] -> `pooled` [B, oh, ow, c], and
// `fused` = smish(pooled + (side + side_bias)) (the dense block's input); `fused` may alias `side`. c % 8 == 0:
// eight channels per item.
extern "C" __global__ void pool_add_smish(const half* x, const half* side, const half* side_bias, half* pooled,
                                          half* fused, int h, int w, int oh, int ow, int c, int64_t count) {
    const int c8 = c / 8;
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < count / 8;
         i += (int64_t)blockDim.x * gridDim.x) {
        const int ch = int(i % c8) * 8;
        const int64_t pix = i / c8;
        const int ox = int(pix % ow), oy = int((pix / ow) % oh);
        const half* plane = x + (pix / ((int64_t)ow * oh)) * (int64_t)h * w * c + ch;
        half2 m[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) m[j] = __half2half2(__ushort_as_half((unsigned short)0xfc00));  // -inf
        for (int y = max(2 * oy - 1, 0); y <= min(2 * oy + 1, h - 1); ++y)
            for (int xx = max(2 * ox - 1, 0); xx <= min(2 * ox + 1, w - 1); ++xx) {
                const uint4 v = *reinterpret_cast<const uint4*>(plane + ((int64_t)y * w + xx) * c);
                const half2* hv = reinterpret_cast<const half2*>(&v);
#pragma unroll
                for (int j = 0; j < 4; ++j) m[j] = __hmax2_nan(m[j], hv[j]);
            }
        const uint4 sv = reinterpret_cast<const uint4*>(side)[i];
        const half* hs = reinterpret_cast<const half*>(&sv);
        const half* hm = reinterpret_cast<const half*>(m);
        uint4 fv;
        half* hf = reinterpret_cast<half*>(&fv);
#pragma unroll
        for (int j = 0; j < 8; ++j) hf[j] = smish_h(__hadd(hm[j], __hadd(hs[j], side_bias[ch + j])));
        reinterpret_cast<uint4*>(pooled)[i] = *reinterpret_cast<const uint4*>(m);
        reinterpret_cast<uint4*>(fused)[i] = fv;
    }
}

// TED's DoubleFusion head + edge map in one pass, per 16 x 16 output tile (block 16 x 16, grid x, y, batch).
// o_k = o_k (bias-free transposed-conv outputs [B, h, w]) + o_bias[k]; x = cat(o1, o2, o3);
// attn = DWconv1(smish(x)) (3 -> 24, groups 3, 3 x 3, zero padding), attn2 = DWconv2(smish(attn)) (24 depthwise);
// fused = smish(sum_c(attn2 + attn)), every step rounded to fp16 as the fp16 modules (the convs and the channel sum
// accumulate in fp32). The map: sigmoid((o1 + o2 + o3 + fused) / 4) in fp32, then safe_step
// (floor(e * (steps + 1)) / steps, at most 1) when steps > 0. Weights [24 * 9] and biases [24]: fp32 copies of the
// fp16 parameters.
#define TILE 16
#define CH 24
extern "C" __global__ void __launch_bounds__(TILE * TILE) teed_head(
    const half* o1, const half* o2, const half* o3, const half* o_bias, const float* w1, const float* b1,
    const float* w2, const float* b2, float* out, int h, int w, int steps) {
    constexpr int A = TILE + 4, B = TILE + 2;
    __shared__ float a[3][A][A];
    __shared__ half act[CH][B][B];
    __shared__ float wt[2][CH * 9], bs[2][CH];
    __shared__ half table[1025];
    const int64_t plane = (int64_t)h * w;
    const int64_t base = blockIdx.z * plane;
    const int x0 = blockIdx.x * TILE, y0 = blockIdx.y * TILE;
    const int tid = threadIdx.y * TILE + threadIdx.x;
    if (tid < CH * 9) {
        wt[0][tid] = w1[tid];
        wt[1][tid] = w2[tid];
    }
    if (tid < CH) {
        bs[0][tid] = b1[tid];
        bs[1][tid] = b2[tid];
    }
    for (int i = tid; i < 1025; i += TILE * TILE) table[i] = smish_tanh_log[i];
    __syncthreads();
    // smish(o_k + bias) with a 2-pixel halo (zero outside the image: DWconv1's padding)
    for (int i = tid; i < 3 * A * A; i += TILE * TILE) {
        const int c = i / (A * A), r = i % (A * A), yy = r / A, xx = r % A;
        const int gy = y0 - 2 + yy, gx = x0 - 2 + xx;
        const half* src = c == 0 ? o1 : c == 1 ? o2 : o3;
        a[c][yy][xx] = (gy >= 0 && gy < h && gx >= 0 && gx < w)
            ? __half2float(smish_t(__hadd(src[base + gy * w + gx], o_bias[c]), table)) : 0.f;
    }
    __syncthreads();
    // act = smish(attn) with a 1-pixel halo (zero outside: DWconv2's padding); one input channel's 8 outputs per item
    for (int i = tid; i < 3 * B * B; i += TILE * TILE) {
        const int c = i / (B * B), r = i % (B * B), yy = r / B, xx = r % B;
        const int gy = y0 - 1 + yy, gx = x0 - 1 + xx;
        const bool inside = gy >= 0 && gy < h && gx >= 0 && gx < w;
        float in[9];
#pragma unroll
        for (int d = 0; d < 9; ++d) in[d] = a[c][yy + d / 3][xx + d % 3];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int k = c * 8 + j;
            float acc = 0.f;
#pragma unroll
            for (int d = 0; d < 9; ++d) acc += wt[0][k * 9 + d] * in[d];
            act[k][yy][xx] = inside ? smish_t(__float2half_rn(acc + bs[0][k]), table) : __float2half(0.f);
        }
    }
    __syncthreads();
    const int tx = threadIdx.x, ty = threadIdx.y, gx = x0 + tx, gy = y0 + ty;
    if (gx >= w || gy >= h) return;
    float sum = 0.f;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        float in[9];
#pragma unroll
        for (int d = 0; d < 9; ++d) in[d] = a[c][ty + 1 + d / 3][tx + 1 + d % 3];
        half t[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int k = c * 8 + j;
            float acc1 = 0.f, acc2 = 0.f;
#pragma unroll
            for (int d = 0; d < 9; ++d) {
                acc1 += wt[0][k * 9 + d] * in[d];
                acc2 += wt[1][k * 9 + d] * __half2float(act[k][ty + d / 3][tx + d % 3]);
            }
            t[j] = __hadd(__float2half_rn(acc2 + bs[1][k]), __float2half_rn(acc1 + bs[0][k]));
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) sum += __half2float(t[j]);
    }
    const half fused = smish_t(__float2half_rn(sum), table);
    const int64_t p = base + gy * w + gx;
    float e = __half2float(__hadd(o1[p], o_bias[0])) + __half2float(__hadd(o2[p], o_bias[1]));
    e = e + __half2float(__hadd(o3[p], o_bias[2]));
    e = (e + __half2float(fused)) / 4.f;
    e = 1.f / (1.f + expf(-e));
    if (steps > 0) e = fminf(floorf(e * float(steps + 1)) / float(steps), 1.f);
    out[p] = e;
}

// Bilinear resize of fp32 planes [n, ih, iw] -> [n, oh, ow], as PyTorch's `interpolate(mode="bilinear",
// align_corners=False)` with an output size (scale = in / out, source index clamped at 0).
extern "C" __global__ void bilinear(const float* src, float* dst, int ih, int iw, int oh, int ow, int64_t count) {
    const float rh = float(ih) / float(oh), rw = float(iw) / float(ow);
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < count; i += (int64_t)blockDim.x * gridDim.x) {
        const int ox = int(i % ow);
        const int64_t t = i / ow;
        const int oy = int(t % oh);
        const float* plane = src + (t / oh) * (int64_t)ih * iw;
        const float sy = fmaxf(__fsub_rn(__fmul_rn(rh, oy + 0.5f), 0.5f), 0.f);
        const float sx = fmaxf(__fsub_rn(__fmul_rn(rw, ox + 0.5f), 0.5f), 0.f);
        const int y0 = int(sy), x0 = int(sx);
        const int yp = y0 < ih - 1, xp = x0 < iw - 1;
        const float ly1 = sy - y0, ly0 = 1.f - ly1, lx1 = sx - x0, lx0 = 1.f - lx1;
        const float* r0 = plane + (int64_t)y0 * iw + x0;
        const float* r1 = r0 + yp * iw;
        dst[i] = ly0 * (lx0 * r0[0] + lx1 * r0[xp]) + ly1 * (lx0 * r1[0] + lx1 * r1[xp]);
    }
}
