// Swin V2 cosine attention: L2-normalise the q and k rows of a packed qkv tensor in place, q also times its head's logit scale.
#include <cuda_fp16.h>

// qkv: [rows, 3, heads, d] fp16 (d = 8 * tpr, tpr a power of two <= 8); one group of tpr lanes per (row, q|k, head).
extern "C" __global__ void __launch_bounds__(256) qk_cosine(__half* qkv, const __half* cosine, long long groups,
                                                            int heads, int tpr) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long g = t / tpr;
    const int lane = (int)(t % tpr);
    const bool live = g < groups;
    uint4 v = make_uint4(0, 0, 0, 0);
    __half* p = qkv;
    int head = 0, which = 0;
    if (live) {
        head = (int)(g % heads);
        const long long r = g / heads;
        which = (int)(r & 1);
        const long long row = r >> 1;
        const long long d = 8LL * tpr;
        p = qkv + (row * 3 * heads + (long long)which * heads + head) * d + lane * 8;
        v = *reinterpret_cast<const uint4*>(p);
    }
    const __half* h = reinterpret_cast<const __half*>(&v);
    float x[8];
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        x[k] = __half2float(h[k]);
        ss += x[k] * x[k];
    }
    for (int o = 1; o < tpr; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (!live) return;
    float s = 1.f / fmaxf(sqrtf(ss), 1e-12f);
    if (which == 0) s *= __half2float(cosine[head]);
    uint4 out;
    __half* o = reinterpret_cast<__half*>(&out);
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = __float2half(x[k] * s);
    *reinterpret_cast<uint4*>(p) = out;
}
