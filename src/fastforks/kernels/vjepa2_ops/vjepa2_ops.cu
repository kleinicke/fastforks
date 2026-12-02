#include <cuda_fp16.h>
#include <stdint.h>

// V-JEPA 2 3D RoPE (head dim 64), in place on q and k of the packed qkv projection [B * N, 3, heads, 64] (fp16).
// Interleaved pairs (2i, 2i + 1) rotate with the per-channel tables cos / sin [N, 64] (fp16):
// out[2i] = x[2i] cos[2i] - x[2i+1] sin[2i], out[2i+1] = x[2i+1] cos[2i+1] + x[2i] sin[2i+1]. The roundings of the
// portable path (torch fp16 `x * cos + stack(-x_odd, x_even) * sin`) are kept: each product and the sum round to fp16,
// so the result is bit-identical. One thread rotates 8 channels (16 bytes) of one (token, q / k, head).
__device__ __forceinline__ float h(float x) { return __half2float(__float2half_rn(x)); }

extern "C" __global__ void rope_qk(uint4* qkv, const uint4* cs, const uint4* sn, int n, int heads, long long total) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {
        int part = int(i & 7);  // 8-channel slice of the head
        long long r = i >> 3;
        int hh = int(r % (2 * heads));  // q heads, then k heads: they are adjacent in the packed row
        long long bt = r / (2 * heads);
        int token = int(bt % n);
        long long at = (bt * 3 * heads + hh) * 8 + part;
        uint4 xv = qkv[at];
        uint4 cv = cs[(long long)token * 8 + part], sv = sn[(long long)token * 8 + part];
        const __half2* x2 = reinterpret_cast<const __half2*>(&xv);
        const __half2* c2 = reinterpret_cast<const __half2*>(&cv);
        const __half2* s2 = reinterpret_cast<const __half2*>(&sv);
        uint4 ov;
        __half2* o2 = reinterpret_cast<__half2*>(&ov);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float2 x = __half22float2(x2[j]), c = __half22float2(c2[j]), s = __half22float2(s2[j]);
            o2[j] = __floats2half2_rn(h(x.x * c.x) + h(-x.y * s.x), h(x.y * c.y) + h(x.x * s.y));
        }
        qkv[at] = ov;
    }
}
