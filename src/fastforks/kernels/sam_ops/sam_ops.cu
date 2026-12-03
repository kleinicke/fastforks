// SAM relative-position attention around SDPA, for qkv rows of the unpadded token grid [gh * gw, 3C] (C = heads * d):
//   sam_pack:   window partition (padded tokens take the qkv bias: the qkv of a zero row) and the augmented operands
//               q' = [q * scale, q . Rh[qy], q . Rw[qx], 0], k' = [k, onehot(ky), onehot(kx), 0], v' = [v, 0]
//               as [windows, heads, wh * ww, dp] (fp32 dot products, one fp16 rounding)
//   sam_unpack: SDPA output [windows, heads, n, >= d] (strided) -> rows [gh * gw, C] in image order (padding dropped)
#include <cuda_fp16.h>
#include <stdint.h>

#define SAM_MAX_C 2048        // heads * d
#define SAM_MAX_SLAB 6144     // (wh + ww) * (d / 2 + 1) half2 words

// One block per window token (all heads): its q row and the Rh[qy] / Rw[qx] slabs in shared memory (slab rows padded
// to an odd word stride), then one thread per (head, column) of the three operand rows.
extern "C" __global__ void __launch_bounds__(256) sam_pack(
    const __half* qkv, const __half* bias, const __half* rh, const __half* rw, __half* qa, __half* ka, __half* va,
    int gh, int gw, int wh, int ww, int nww, int heads, int d, int dp, float scale) {
    __shared__ float qs[SAM_MAX_C];
    __shared__ __half2 slab[SAM_MAX_SLAB];
    const int n = wh * ww;
    const long long tok = blockIdx.x;
    const int win = (int)(tok / n), i = (int)(tok % n);
    const int ly = i / ww, lx = i % ww;
    const int gy = (win / nww) * wh + ly, gx = (win % nww) * ww + lx;
    const int c = heads * d, d2 = d / 2, rs = d2 + 1;
    const __half* src = (gy < gh && gx < gw) ? qkv + ((long long)gy * gw + gx) * 3 * c : bias;
    for (int j = threadIdx.x; j < c; j += blockDim.x) qs[j] = __half2float(src[j]);
    const __half2* rh2 = reinterpret_cast<const __half2*>(rh + (long long)ly * wh * d);
    const __half2* rw2 = reinterpret_cast<const __half2*>(rw + (long long)lx * ww * d);
    for (int j = threadIdx.x; j < (wh + ww) * d2; j += blockDim.x) {
        const int r = j / d2, e = j % d2;
        slab[r * rs + e] = r < wh ? rh2[j] : rw2[j - wh * d2];
    }
    __syncthreads();
    const long long base = ((long long)win * heads * n + i) * dp;  // head 0
    const int chunks = dp / 8;  // 8 columns (16 bytes) per thread and operand
    for (int t = threadIdx.x; t < heads * chunks; t += blockDim.x) {
        const int head = t / chunks, col0 = (t % chunks) * 8;
        const long long o = base + (long long)head * n * dp + col0;
        uint4 qv, kv, vv;
        __half* q = reinterpret_cast<__half*>(&qv);
        __half* k = reinterpret_cast<__half*>(&kv);
        __half* v = reinterpret_cast<__half*>(&vv);
        if (col0 < d) {  // d % 8 == 0: a whole chunk of q / k / v
            const float* qh = qs + head * d + col0;
#pragma unroll
            for (int e = 0; e < 8; ++e) q[e] = __float2half(qh[e] * scale);
            kv = *reinterpret_cast<const uint4*>(src + c + head * d + col0);
            vv = *reinterpret_cast<const uint4*>(src + 2 * c + head * d + col0);
        } else {
            float acc[8];
            int r0 = col0 - d;
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] = 0.f;
            const float2* qh = reinterpret_cast<const float2*>(qs + head * d);
            for (int j = 0; j < d2; ++j) {
                const float2 qq = qh[j];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (r0 + e < wh + ww) {
                        const float2 f = __half22float2(slab[(r0 + e) * rs + j]);
                        acc[e] = fmaf(qq.x, f.x, fmaf(qq.y, f.y, acc[e]));
                    }
                }
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = r0 + e;
                const bool rel = r < wh + ww;
                q[e] = __float2half(rel ? acc[e] : 0.f);
                k[e] = __float2half(rel && r == (r < wh ? ly : wh + lx) ? 1.f : 0.f);
                v[e] = __float2half(0.f);
            }
        }
        *reinterpret_cast<uint4*>(qa + o) = qv;
        *reinterpret_cast<uint4*>(ka + o) = kv;
        *reinterpret_cast<uint4*>(va + o) = vv;
    }
}

extern "C" __global__ void __launch_bounds__(256) sam_unpack(
    const __half* att, __half* out, long long sb, long long sh, long long sn, int gw, int wh, int ww, int nww,
    int heads, int d, long long total) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;  // one half2 of out
    if (t >= total) return;
    const int d2 = d / 2;
    const int j = (int)(t % d2);
    const long long r = t / d2;
    const int head = (int)(r % heads);
    const long long tok = r / heads;
    const int gy = (int)(tok / gw), gx = (int)(tok % gw);
    const long long win = (long long)(gy / wh) * nww + gx / ww;
    const long long i = (long long)(gy % wh) * ww + gx % ww;
    const __half2 v = *reinterpret_cast<const __half2*>(att + win * sb + head * sh + i * sn + 2 * j);
    reinterpret_cast<__half2*>(out)[t] = v;
}
