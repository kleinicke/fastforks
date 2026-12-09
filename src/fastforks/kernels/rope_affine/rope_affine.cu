// RoPE of group-normalised q / k with the LayerNorm affine folded in, in one pass. Replaces (all fp16, each op rounded once)
//   addcmul(addcmul(bb*cos, swap(bb), sin), nrm, w*cos).addcmul_(swap(nrm), swap(w)*sin)
// swap(t) exchanges the two 16-wide quarters inside each 32-wide half of the last (64) dim, i.e. index j ^ 16.
// norm_rope_affine also does the group_norm before it (one group per 64-row, no affine, fp32 statistics, fp16 output).
#include <cuda_fp16.h>

__device__ __forceinline__ float rd(float x) { return __half2float(__float2half(x)); }

// The affine + rotary chain on 8 elements: x / xr the normalised chunk and its swapped partner.
__device__ __forceinline__ uint4 chain8(const __half* x, const __half* xr, const __half* w, const __half* bb,
                                        const __half* cs, const __half* sn, int which, long long tok, int j, int sj) {
    const uint4 wv = *reinterpret_cast<const uint4*>(w + which * 64 + j);
    const uint4 ws = *reinterpret_cast<const uint4*>(w + which * 64 + sj);
    const uint4 bv = *reinterpret_cast<const uint4*>(bb + which * 64 + j);
    const uint4 bs = *reinterpret_cast<const uint4*>(bb + which * 64 + sj);
    const uint4 cv = *reinterpret_cast<const uint4*>(cs + tok * 64 + j);
    const uint4 sv = *reinterpret_cast<const uint4*>(sn + tok * 64 + j);
    const __half* wj = reinterpret_cast<const __half*>(&wv);
    const __half* wr = reinterpret_cast<const __half*>(&ws);
    const __half* bj = reinterpret_cast<const __half*>(&bv);
    const __half* br = reinterpret_cast<const __half*>(&bs);
    const __half* c = reinterpret_cast<const __half*>(&cv);
    const __half* s = reinterpret_cast<const __half*>(&sv);
    uint4 ov;
    __half* o = reinterpret_cast<__half*>(&ov);
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        const float cc = __half2float(c[i]), ss = __half2float(s[i]);
        const float t0 = rd(__half2float(bj[i]) * cc);
        const float a = rd(fmaf(__half2float(br[i]), ss, t0));
        const float w1 = rd(__half2float(wj[i]) * cc);
        const float w2 = rd(__half2float(wr[i]) * ss);
        const float b = rd(fmaf(__half2float(x[i]), w1, a));
        o[i] = __float2half(fmaf(__half2float(xr[i]), w2, b));
    }
    return ov;
}

// nrm, out: [tokens, 2, heads, 64]; w, bb: [2, 64]; cos, sin: [tokens, 64]. One thread per 8 consecutive elements.
extern "C" __global__ void __launch_bounds__(256) rope_affine(const __half* nrm, const __half* w, const __half* bb,
                                                              const __half* cs, const __half* sn, __half* out,
                                                              long long vecs, int heads) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= vecs) return;
    const int jv = (int)(t & 7);
    const long long r = t >> 3;
    const int which = (int)((r / heads) & 1);
    const long long tok = r / (2 * heads);
    const int j = jv * 8, sj = (jv ^ 2) * 8;
    const uint4 xv = *reinterpret_cast<const uint4*>(nrm + r * 64 + j);
    const uint4 xs = *reinterpret_cast<const uint4*>(nrm + r * 64 + sj);
    const uint4 ov = chain8(reinterpret_cast<const __half*>(&xv), reinterpret_cast<const __half*>(&xs), w, bb, cs, sn,
                            which, tok, j, sj);
    *reinterpret_cast<uint4*>(out + r * 64 + j) = ov;
}

// group_norm of one 64-row held by 8 lanes (8 fp16 each): two-pass fp32 mean / variance (shuffle reductions),
// y = half(x * rstd - mean * rstd) as group_norm.
__device__ __forceinline__ uint4 row_norm8(uint4 xv, float eps) {
    const __half* x = reinterpret_cast<const __half*>(&xv);
    float f[8], sum = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        f[i] = __half2float(x[i]);
        sum += f[i];
    }
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 4);
    const float mean = sum * (1.f / 64.f);
    float sq = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        const float d = f[i] - mean;
        sq = fmaf(d, d, sq);
    }
    sq += __shfl_xor_sync(0xffffffffu, sq, 1);
    sq += __shfl_xor_sync(0xffffffffu, sq, 2);
    sq += __shfl_xor_sync(0xffffffffu, sq, 4);
    const float rstd = rsqrtf(sq * (1.f / 64.f) + eps);
    const float shift = -mean * rstd;
    uint4 yv;
    __half* y = reinterpret_cast<__half*>(&yv);
    #pragma unroll
    for (int i = 0; i < 8; i++) y[i] = __float2half(fmaf(f[i], rstd, shift));
    return yv;
}

__device__ __forceinline__ uint4 shfl_xor4(uint4 v, int m) {
    v.x = __shfl_xor_sync(0xffffffffu, v.x, m);
    v.y = __shfl_xor_sync(0xffffffffu, v.y, m);
    v.z = __shfl_xor_sync(0xffffffffu, v.z, m);
    v.w = __shfl_xor_sync(0xffffffffu, v.w, m);
    return v;
}

// qk, out: [tokens, 2, heads, 64] raw q|k; the rest as rope_affine: row_norm8, then the chain on the fp16 y.
extern "C" __global__ void __launch_bounds__(256) norm_rope_affine(const __half* qk, const __half* w, const __half* bb,
                                                                   const __half* cs, const __half* sn, __half* out,
                                                                   long long vecs, int heads, float eps) {
    const long long t0 = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const bool live = t0 < vecs;  // vecs % 8 == 0: a row's 8 lanes are all live or all not; dead ones redo the last row
    const long long t = live ? t0 : vecs - 8 + (t0 & 7);
    const int jv = (int)(t & 7);
    const long long r = t >> 3;
    const int which = (int)((r / heads) & 1);
    const long long tok = r / (2 * heads);
    const int j = jv * 8, sj = (jv ^ 2) * 8;
    const uint4 yv = row_norm8(*reinterpret_cast<const uint4*>(qk + r * 64 + j), eps);
    const __half* y = reinterpret_cast<const __half*>(&yv);
    const uint4 ys = shfl_xor4(yv, 2);  // the swapped partner chunk lives in lane ^ 2 of the same row
    const uint4 ov = chain8(y, reinterpret_cast<const __half*>(&ys), w, bb, cs, sn, which, tok, j, sj);
    if (live) *reinterpret_cast<uint4*>(out + r * 64 + j) = ov;
}

// norm_rope_affine with the plain chain and a half swap (LingBot-Map global blocks; same rounding as the torch ops):
//   y = addcmul(bb, group_norm(qk), w); out = addcmul(y * cos, y.roll(32, -1), sin)
extern "C" __global__ void __launch_bounds__(256) norm_rope_half(const __half* qk, const __half* w, const __half* bb,
                                                                 const __half* cs, const __half* sn, __half* out,
                                                                 long long vecs, int heads, float eps) {
    const long long t0 = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const bool live = t0 < vecs;
    const long long t = live ? t0 : vecs - 8 + (t0 & 7);
    const int j = (int)(t & 7) * 8;
    const long long r = t >> 3;
    const int which = (int)((r / heads) & 1);
    const long long tok = r / (2 * heads);
    uint4 yv = row_norm8(*reinterpret_cast<const uint4*>(qk + r * 64 + j), eps);
    const uint4 wv = *reinterpret_cast<const uint4*>(w + which * 64 + j);
    const uint4 bv = *reinterpret_cast<const uint4*>(bb + which * 64 + j);
    const uint4 cv = *reinterpret_cast<const uint4*>(cs + tok * 64 + j);
    const uint4 sv = *reinterpret_cast<const uint4*>(sn + tok * 64 + j);
    __half* y = reinterpret_cast<__half*>(&yv);
    const __half* wj = reinterpret_cast<const __half*>(&wv);
    const __half* bj = reinterpret_cast<const __half*>(&bv);
    const __half* c = reinterpret_cast<const __half*>(&cv);
    const __half* s = reinterpret_cast<const __half*>(&sv);
    #pragma unroll
    for (int i = 0; i < 8; i++) y[i] = __float2half(fmaf(__half2float(y[i]), __half2float(wj[i]), __half2float(bj[i])));
    const uint4 ys = shfl_xor4(yv, 4);  // roll(32) of a 64-row: chunk j ^ 32 lives in lane ^ 4
    const __half* yr = reinterpret_cast<const __half*>(&ys);
    uint4 ov;
    __half* o = reinterpret_cast<__half*>(&ov);
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        const float yc = rd(__half2float(y[i]) * __half2float(c[i]));
        o[i] = __float2half(fmaf(__half2float(yr[i]), __half2float(s[i]), yc));
    }
    if (live) *reinterpret_cast<uint4*>(out + r * 64 + j) = ov;
}
