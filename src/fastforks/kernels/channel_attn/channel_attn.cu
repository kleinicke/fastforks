// Scores of channel ("transposed") attention (FastForks): per head q^T k / (|q| |k|), sums over all tokens, from the
// packed fp16 tokens [q | k | v]. `gram{D}` reads q and k once and writes the d x d products and the squared norms of a
// share of the tokens (tensor cores and sums in fp32), `scores` adds the shares and normalises, `products` (DaViT)
// multiplies them by a constant instead.
#include <cuda_fp16.h>
#include <stdint.h>
#include "tensor_core.h"

namespace {

constexpr int T = 64;  // tokens per stage, 16 a warp

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// The transposed 8 x 8 blocks at `p`.
__device__ __forceinline__ void ldmatrix_t(uint32_t r[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_addr(p)));
}

__device__ __forceinline__ float squares(uint32_t a, uint32_t b) {
    const float2 x = __half22float2(*reinterpret_cast<__half2*>(&a));
    const float2 y = __half22float2(*reinterpret_cast<__half2*>(&b));
    return x.x * x.x + x.y * x.y + y.x * y.x + y.y * y.y;
}

// Rows of D halves; the XOR spreads the 8 rows of one `ldmatrix` chunk over the banks.
template <int D>
__device__ __forceinline__ __half* at(__half* base, int row, int chunk) {
    const int swap = D == 64 ? row & 7 : D % 32 == 0 ? (row >> 1) & 3 : (row >> 2) & 1;
    return base + row * D + 8 * (chunk ^ swap);
}

// t: token 0's q ([batch, token] strides sb, sn; k follows q after c channels), d <= D channels a head, both even.
// Grid (heads, shares, batch); part [batch, head, share, d d + 2 d]. Two groups of four warps halve q's channels past 64.
template <int D>
__device__ __forceinline__ void gram(const __half* t, float* part, int64_t sb, int64_t sn, int n, int c, int d,
                                     int share) {
    __shared__ __align__(16) __half sm[2][2][T * D];
    static_assert(sizeof(float) * (D * D + 2 * D) <= sizeof(sm), "the sums fit the stages");
    constexpr int GROUPS = D > 64 ? 2 : 1, THREADS = 128 * GROUPS, Q = D / GROUPS;
    const int tid = threadIdx.x, lane = tid & 31, warp = (tid >> 5) & 3, group = tid >> 7;
    const int first = blockIdx.y * share, last = min(first + share, n);
    const __half* q = t + blockIdx.z * sb + blockIdx.x * d;
    auto load = [&](int stage, int from) {
        for (int i = tid; i < T * d; i += THREADS) {  // 2 channels of q, then of k
            const int side = i >= T * d / 2, e = i - side * (T * d / 2);
            const int row = e / (d / 2), ch = 2 * (e - row * (d / 2));
            const bool ok = from + row < last;
            const __half* src = q + side * c + (ok ? int64_t(from + row) * sn + ch : 0);
            cp4(at<D>(sm[stage][side], row, ch / 8) + ch % 8, src, ok);
        }
        cp_commit();
    };
    for (int i = tid; i < 4 * T * D / 2; i += THREADS) reinterpret_cast<uint32_t*>(sm)[i] = 0;  // channels past d
    float s[Q / 16][D / 8][4], nq[Q / 16][2], nk[D / 8];
#pragma unroll
    for (int i = 0; i < Q / 16; ++i) {
        nq[i][0] = nq[i][1] = 0.f;
#pragma unroll
        for (int j = 0; j < D / 8; ++j) s[i][j][0] = s[i][j][1] = s[i][j][2] = s[i][j][3] = 0.f;
    }
#pragma unroll
    for (int j = 0; j < D / 8; ++j) nk[j] = 0.f;
    __syncthreads();
    load(0, first);
    for (int from = first, stage = 0; from < last; from += T, stage ^= 1) {
        cp_wait<0>();
        __syncthreads();
        if (from + T < last) load(stage ^ 1, from + T);
        const int row = warp * 16 + (lane & 7), m = lane >> 3;
        uint32_t a[Q / 16][4];
#pragma unroll
        for (int i = 0; i < Q / 16; ++i) {
            ldmatrix_t(a[i], at<D>(sm[stage][0], row + 8 * (m >> 1), 2 * i + (m & 1) + group * Q / 8));
            nq[i][0] += squares(a[i][0], a[i][2]);
            nq[i][1] += squares(a[i][1], a[i][3]);
        }
#pragma unroll
        for (int j = 0; j < D / 16; ++j) {
            uint32_t b[4];
            ldmatrix_t(b, at<D>(sm[stage][1], row + 8 * (m & 1), 2 * j + (m >> 1)));
            nk[2 * j] += squares(b[0], b[1]);
            nk[2 * j + 1] += squares(b[2], b[3]);
#pragma unroll
            for (int i = 0; i < Q / 16; ++i) {
                mma16816(s[i][2 * j], a[i], b[0], b[1]);
                mma16816(s[i][2 * j + 1], a[i], b[2], b[3]);
            }
        }
    }
    // the four warps' sums, in order
    float* sum = reinterpret_cast<float*>(sm);
    for (int w = 0; w < 4; ++w) {
        __syncthreads();
        if (w != warp) continue;
        auto add = [&](int e, float x) { sum[e] = w ? sum[e] + x : x; };
#pragma unroll
        for (int i = 0; i < Q / 16; ++i) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int y = group * Q + 16 * i + 8 * r + (lane >> 2);
                float v = nq[i][r];
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                if ((lane & 3) == 0) add(D * D + y, v);
#pragma unroll
                for (int j = 0; j < D / 8; ++j)
#pragma unroll
                    for (int o = 0; o < 2; ++o) add(y * D + 8 * j + 2 * (lane & 3) + o, s[i][j][2 * r + o]);
            }
        }
#pragma unroll
        for (int j = 0; j < D / 8; ++j) {
            float v = nk[j];
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            if (group == 0 && (lane & 3) == 0) add(D * D + D + 8 * j + (lane >> 2), v);
        }
    }
    __syncthreads();
    const int size = d * d + 2 * d;
    part += (int64_t(blockIdx.z * gridDim.x + blockIdx.x) * gridDim.y + blockIdx.y) * size;
    for (int e = tid; e < size; e += THREADS) {
        const int y = e / d, x = e - y * d;
        part[e] = sum[y < d ? y * D + x : D * D + (y - d) * D + x];
    }
}

}  // namespace

#define GRAM(D)                                                                                                       \
    extern "C" __global__ void gram##D(const __half* t, float* part, int64_t sb, int64_t sn, int n, int c, int d,     \
                                       int share) {                                                                   \
        gram<D>(t, part, sb, sn, n, c, d, share);                                                                     \
    }
GRAM(16) GRAM(32) GRAM(48) GRAM(64) GRAM(96)

// out [maps, d, d]: a thread per entry
extern "C" __global__ void scores(const float* __restrict__ part, float* __restrict__ out, int maps, int d,
                                  int shares) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, map = i / (d * d), e = i - map * d * d, size = d * d + 2 * d;
    if (map >= maps) return;
    const int y = e / d;
    const float* p = part + int64_t(map) * shares * size;
    float s = 0.f, a = 0.f, b = 0.f;
#pragma unroll 8
    for (int j = 0; j < shares; ++j) {
        s += p[j * size + e];
        a += p[j * size + d * d + y];
        b += p[j * size + d * d + d + e - y * d];
    }
    out[i] = s / (fmaxf(sqrtf(a), 1e-12f) * fmaxf(sqrtf(b), 1e-12f));
}

extern "C" __global__ void products(const float* __restrict__ part, float* __restrict__ out, int maps, int d,
                                    int shares, float scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, map = i / (d * d), e = i - map * d * d, size = d * d + 2 * d;
    if (map >= maps) return;
    const float* p = part + int64_t(map) * shares * size + e;
    float s = 0.f;
#pragma unroll 8
    for (int j = 0; j < shares; ++j) s += p[j * size];
    out[i] = s * scale;
}
