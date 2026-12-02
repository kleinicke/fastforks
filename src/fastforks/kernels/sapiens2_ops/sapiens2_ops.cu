#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

// Sapiens2 (head dim 64). One warp per (token, head): the lane holds element l and l + 32, which are exactly the
// pairs RoPE rotates. The roundings of the portable path are kept: the RMSNorm output in fp16, then the bf16
// product, product and sum of the rotation (torch bf16 mul / cat / add), then back to fp16.
__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__device__ __forceinline__ void head_norm_rope(const half* src, const half* w, const __nv_bfloat16* sn,
        const __nv_bfloat16* cs, half* dst, int lane, int token, int extra, float eps) {
    float x1 = __half2float(src[lane]), x2 = __half2float(src[lane + 32]);
    float ss = x1 * x1 + x2 * x2;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    float r = rsqrtf(ss * (1.f / 64.f) + eps);
    float y1 = __half2float(__float2half_rn(x1 * r * __half2float(w[lane])));
    float y2 = __half2float(__float2half_rn(x2 * r * __half2float(w[lane + 32])));
    float o1, o2;
    if (token < extra) {  // the extra tokens only take the bf16 round trip
        o1 = bf(y1);
        o2 = bf(y2);
    } else {
        long long p = (long long)(token - extra) * 64;
        float b1 = bf(y1), b2 = bf(y2);
        float c1 = __bfloat162float(cs[p + lane]), c2 = __bfloat162float(cs[p + lane + 32]);
        float s1 = __bfloat162float(sn[p + lane]), s2 = __bfloat162float(sn[p + lane + 32]);
        o1 = bf(bf(b1 * c1) + bf(-b2 * s1));
        o2 = bf(bf(b2 * c2) + bf(b1 * s2));
    }
    dst[lane] = __float2half_rn(o1);
    dst[lane + 32] = __float2half_rn(o2);
}

// qkv: [tokens, (heads + 2 kv) 64] packed q | k | v of one batch-flattened GEMM; out: [tokens, heads, 64] (a
// [B, h, N, d] view by transpose), key / value heads repeated to `heads`.
extern "C" __global__ void qkv_prep(const half* qkv, const half* qw, const half* kw, const __nv_bfloat16* sn,
        const __nv_bfloat16* cs, half* qo, half* ko, half* vo, int n, int heads, int kvh, int extra,
        float eps, long long total) {
    int lane = threadIdx.x & 31;
    long long warps = (long long)gridDim.x * (blockDim.x >> 5);
    int ld = (heads + 2 * kvh) * 64;
    int rep = heads / kvh;
    for (long long w = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5; w < total; w += warps) {
        int h = int(w % heads);
        long long bt = w / heads;
        int token = int(bt % n);
        int g = h / rep;
        const half* row = qkv + bt * ld;
        long long o = (bt * heads + h) * 64;
        head_norm_rope(row + h * 64, qw, sn, cs, qo + o, lane, token, extra, eps);
        head_norm_rope(row + (heads + g) * 64, kw, sn, cs, ko + o, lane, token, extra, eps);
        const half* v = row + (heads + kvh + g) * 64;
        vo[o + lane] = v[lane];
        vo[o + lane + 32] = v[lane + 32];
    }
}

// InstanceNorm statistics of a channels-last fp16 map [B, HW, C]: per (b, c) sums of (x - shift) and its square over
// one of `splits` slices of the pixels (the shift, the first pixel, keeps the fp32 variance well conditioned).
extern "C" __global__ void inorm_stats(const half* x, float* part, int hw, int c, int splits) {
    __shared__ float s1[8][33], s2[8][33];
    int cc = blockIdx.x * 32 + threadIdx.x, b = blockIdx.y, sp = blockIdx.z;
    int per = (hw + splits - 1) / splits, lo = sp * per, hi = min(hw, lo + per);
    const half* base = x + (long long)b * hw * c;
    bool live = cc < c;  // the last tile of a width that is no multiple of 32 has idle lanes
    float shift = live ? __half2float(base[cc]) : 0.f;
    float a = 0.f, q = 0.f;
    for (int i = lo + threadIdx.y; live && i < hi; i += 8) {
        float d = __half2float(base[(long long)i * c + cc]) - shift;
        a += d;
        q += d * d;
    }
    s1[threadIdx.y][threadIdx.x] = a;
    s2[threadIdx.y][threadIdx.x] = q;
    __syncthreads();
    if (threadIdx.y == 0 && live) {
        for (int j = 1; j < 8; j++) {
            a += s1[j][threadIdx.x];
            q += s2[j][threadIdx.x];
        }
        float* o = part + (((long long)b * splits + sp) * c + cc) * 2;
        o[0] = a;
        o[1] = q;
    }
}

// (a, b) per (batch, channel) as the portable path rounds them: var and mean in fp16, a = rsqrt(var + eps) in fp32,
// b = fp16(-mean * a), then a as fp16.
extern "C" __global__ void inorm_finalize(const half* x, const float* part, float* ab, int hw, int c, int splits,
        float eps, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int b = i / c, cc = i % c;
    float s1 = 0.f, s2 = 0.f;
    for (int s = 0; s < splits; s++) {
        const float* p = part + (((long long)b * splits + s) * c + cc) * 2;
        s1 += p[0];
        s2 += p[1];
    }
    float shift = __half2float(x[(long long)b * hw * c + cc]);
    float m = s1 / hw;
    float var = fmaxf(s2 / hw - m * m, 0.f);
    float mh = __half2float(__float2half_rn(shift + m));
    float vh = __half2float(__float2half_rn(var));
    float a = rsqrtf(vh + eps);
    float bb = __half2float(__float2half_rn(-mh * a));
    ab[2 * i] = __half2float(__float2half_rn(a));
    ab[2 * i + 1] = bb;
}

// x <- silu(b + x * a) in place, two channels per thread.
extern "C" __global__ void inorm_apply(half2* x, const float* ab, int hw, int c, long long pairs) {
    int cp = c >> 1;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < pairs;
         i += (long long)gridDim.x * blockDim.x) {
        long long b = i / ((long long)hw * cp);
        int c0 = int(i % cp) * 2;
        const float* p = ab + (b * c + c0) * 2;
        float2 v = __half22float2(x[i]);
        float y0 = __half2float(__float2half_rn(p[1] + v.x * p[0]));
        float y1 = __half2float(__float2half_rn(p[3] + v.y * p[2]));
        x[i] = __floats2half2_rn(y0 / (1.f + expf(-y0)), y1 / (1.f + expf(-y1)));
    }
}
