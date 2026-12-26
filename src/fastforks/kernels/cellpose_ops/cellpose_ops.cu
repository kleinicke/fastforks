#include <cuda_fp16.h>
#include <stdint.h>

// Cellpose-SAM global attention on a 32 x 32 token grid, head dim 64: the operands of the `augmented` form of
// `shared.sam_attention` (decomposed relative-position bias folded into a head dim of 64 + 32 + 32 = 128) built in one
// pass over the packed qkv projection, so SDPA runs at head dim 128 without a dense bias mask.
//   qa = [q * 1/8 | q . Rh[hq] | q . Rw[wq]],  ka = [k | onehot(hk) | onehot(wk)],  v = v (head-major)
// with the roundings of the torch augmented path: q / 8 is exact in fp16, each relative term is an fp32 dot product
// rounded to fp16 (the einsum), the one-hot columns are exact.

__device__ __forceinline__ double times(double a, double b) { return __dmul_rn(a, b); }  // never fused with an addition
__device__ __forceinline__ float times(float a, float b) { return __fmul_rn(a, b); }

// One heat-diffusion step of the flow check: `out[c] = sum(t over c and its neighbours of the same mask) / 9`, then + 1
// at the masks' centres (not in the last step). The nine values go in turn to four sums, which are added in order: as
// torch sums nine rows, bit for bit.
// centre: [n] the pixels' places in a map `width` wide; near: [n] bit i: neighbour i is of the same mask, bit 8: a centre
template <typename T>
__device__ __forceinline__ void diffuse(const int* __restrict__ centre, const int* __restrict__ near,
        const T* __restrict__ t, T* __restrict__ out, int n, int width, int last) {
    const int by[8] = {-width, width, -1, 1, -width - 1, -width + 1, width - 1, width + 1};
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        const int c = centre[i], m = near[i];
        T sum[4] = {t[c]};
#pragma unroll
        for (int k = 0; k < 8; ++k)
            if (m >> k & 1) sum[(k + 1) % 4] += t[c + by[k]];
        const T heat = times(sum[0] + sum[1] + sum[2] + sum[3], (T)1 / 9);  // torch divides by a number as a product with its reciprocal
        out[c] = (m >> 8 && !last) ? heat + 1 : heat;
    }
}

extern "C" __global__ void diffuse64(const int* centre, const int* near, const double* t, double* out, int n,
        int width, int last) {
    diffuse(centre, near, t, out, n, width, last);
}

extern "C" __global__ void diffuse32(const int* centre, const int* near, const float* t, float* out, int n,
        int width, int last) {
    diffuse(centre, near, t, out, n, width, last);
}

// `steps` steps of n points along a flow field, `pt = clamp(pt + grid_sample(im, pt, align_corners=False), -1, 1)`, with
// the operations and contractions of PyTorch's CUDA grid_sample: bit for bit.
// im: [2, h, w] the step in x and y; pt: [n, 2] x, y in -1 .. 1, overwritten
extern "C" __global__ void follow(const float* __restrict__ im, float2* __restrict__ pt, int n, int h, int w, int steps) {
    const float* v = im + (long long)h * w;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        float2 p = pt[i];
        for (int s = 0; s < steps; ++s) {
            const float x = __fmaf_rn(p.x + 1.f, (float)w, -1.f) / 2.f, y = __fmaf_rn(p.y + 1.f, (float)h, -1.f) / 2.f;
            const float x0 = floorf(x), y0 = floorf(y), x1 = x0 + 1.f, y1 = y0 + 1.f;
            const float weight[4] = {times(x1 - x, y1 - y), times(x - x0, y1 - y), times(x1 - x, y - y0), times(x - x0, y - y0)};
            const int c = (int)x0, r = (int)y0;
            float dx = 0.f, dy = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int cx = c + (k & 1), cy = r + (k >> 1);
                if (cx < 0 || cx >= w || cy < 0 || cy >= h) continue;
                const long long at = (long long)cy * w + cx;
                dx = __fmaf_rn(im[at], weight[k], dx);
                dy = __fmaf_rn(v[at], weight[k], dy);
            }
            p = make_float2(fminf(fmaxf(p.x + dx, -1.f), 1.f), fminf(fmaxf(p.y + dy, -1.f), 1.f));
        }
        pt[i] = p;
    }
}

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
