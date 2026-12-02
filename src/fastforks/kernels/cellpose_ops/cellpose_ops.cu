#include <cuda_fp16.h>
#include <stdint.h>

// Cellpose-SAM global attention on a 32 x 32 token grid, head dim 64: the operands of the `augmented` form of
// `shared.sam_attention` (decomposed relative-position bias folded into a head dim of 64 + 32 + 32 = 128) built in one
// pass over the packed qkv projection, so SDPA runs at head dim 128 without a dense bias mask.
//   qa = [q * 1/8 | q . Rh[hq] | q . Rw[wq]],  ka = [k | onehot(hk) | onehot(wk)],  v = v (head-major)
// with the roundings of the torch augmented path: q / 8 is exact in fp16, each relative term is an fp32 dot product
// rounded to fp16 (the einsum), the one-hot columns are exact.

constexpr int SIDE = 32;  // token grid side
constexpr int HD = 64;    // head dim
constexpr int AD = HD + 2 * SIDE;

// qkv: [B, N, 3, heads, 64] fp16 (N = 32 * 32); rht / rwt: [32 (query row / column), 64 (channel), 32 (key)] fp16;
// qa / ka: [B, heads, N, 128]; vo: [B, heads, N, 64]. One block per (batch, token), one warp per head; the token's
// two relative-position tables are staged in shared memory once for all heads.
extern "C" __global__ void aug_prep(const half* __restrict__ qkv, const half* __restrict__ rht,
        const half* __restrict__ rwt, half* __restrict__ qa, half* __restrict__ ka, half* __restrict__ vo, int heads) {
    __shared__ __align__(16) half tab[2][HD * SIDE];
    const int n_tok = SIDE * SIDE;
    const long long bn = blockIdx.x;  // b * N + n
    const int n = (int)(bn % n_tok);
    const long long b = bn / n_tok;
    const int hq = n / SIDE, wq = n % SIDE;
    {
        const uint4* sh = reinterpret_cast<const uint4*>(rht + (long long)hq * HD * SIDE);
        const uint4* sw = reinterpret_cast<const uint4*>(rwt + (long long)wq * HD * SIDE);
        uint4* dh = reinterpret_cast<uint4*>(tab[0]);
        uint4* dw = reinterpret_cast<uint4*>(tab[1]);
        for (int i = threadIdx.x; i < HD * SIDE / 8; i += blockDim.x) {
            dh[i] = sh[i];
            dw[i] = sw[i];
        }
    }
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int c = heads * HD;
    for (int head = threadIdx.x >> 5; head < heads; head += blockDim.x >> 5) {
        const half* src = qkv + bn * 3 * c + head * HD + 2 * lane;
        const __half2 q = *reinterpret_cast<const __half2*>(src);
        const __half2 k = *reinterpret_cast<const __half2*>(src + c);
        const __half2 v = *reinterpret_cast<const __half2*>(src + 2 * c);
        const uint32_t qbits = *reinterpret_cast<const uint32_t*>(&q);
        float ah0 = 0.f, ah1 = 0.f, aw0 = 0.f, aw1 = 0.f;
#pragma unroll 8
        for (int c2 = 0; c2 < HD / 2; ++c2) {
            uint32_t bits = __shfl_sync(0xffffffffu, qbits, c2);
            const __half2 qq = *reinterpret_cast<const __half2*>(&bits);
            const float q0 = __low2float(qq), q1 = __high2float(qq);
            ah0 = fmaf(q0, __half2float(tab[0][(2 * c2) * SIDE + lane]), ah0);
            ah1 = fmaf(q1, __half2float(tab[0][(2 * c2 + 1) * SIDE + lane]), ah1);
            aw0 = fmaf(q0, __half2float(tab[1][(2 * c2) * SIDE + lane]), aw0);
            aw1 = fmaf(q1, __half2float(tab[1][(2 * c2 + 1) * SIDE + lane]), aw1);
        }
        const long long row = (b * heads + head) * n_tok + n;
        half* qr = qa + row * AD;
        half* kr = ka + row * AD;
        *reinterpret_cast<__half2*>(qr + 2 * lane) = __hmul2(q, __float2half2_rn(0.125f));
        qr[HD + lane] = __float2half_rn(ah0 + ah1);
        qr[HD + SIDE + lane] = __float2half_rn(aw0 + aw1);
        *reinterpret_cast<__half2*>(kr + 2 * lane) = k;
        kr[HD + lane] = __float2half_rn(lane == hq ? 1.f : 0.f);  // the key's own row / column (key token = n)
        kr[HD + SIDE + lane] = __float2half_rn(lane == wq ? 1.f : 0.f);
        *reinterpret_cast<__half2*>(vo + row * HD + 2 * lane) = v;
    }
}
