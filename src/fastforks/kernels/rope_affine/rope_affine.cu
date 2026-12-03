// RoPE of group-normalised q / k with the LayerNorm affine folded in, in one pass. Replaces (all fp16, each op rounded once)
//   addcmul(addcmul(bb*cos, swap(bb), sin), nrm, w*cos).addcmul_(swap(nrm), swap(w)*sin)
// swap(t) exchanges the two 16-wide quarters inside each 32-wide half of the last (64) dim, i.e. index j ^ 16.
#include <cuda_fp16.h>

__device__ __forceinline__ float rd(float x) { return __half2float(__float2half(x)); }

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
    const uint4 wv = *reinterpret_cast<const uint4*>(w + which * 64 + j);
    const uint4 ws = *reinterpret_cast<const uint4*>(w + which * 64 + sj);
    const uint4 bv = *reinterpret_cast<const uint4*>(bb + which * 64 + j);
    const uint4 bs = *reinterpret_cast<const uint4*>(bb + which * 64 + sj);
    const uint4 cv = *reinterpret_cast<const uint4*>(cs + tok * 64 + j);
    const uint4 sv = *reinterpret_cast<const uint4*>(sn + tok * 64 + j);
    const __half* x = reinterpret_cast<const __half*>(&xv);
    const __half* xr = reinterpret_cast<const __half*>(&xs);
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
    *reinterpret_cast<uint4*>(out + r * 64 + j) = ov;
}
