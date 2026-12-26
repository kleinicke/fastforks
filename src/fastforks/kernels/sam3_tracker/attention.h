// Memory attention of SAM 2 and SAM 3: one head, softmax(Q K^T / 16) V with 256 columns in Q and K and DV in V and O.
// The online softmax of `flash_hacc` (PyTorch's flash attention) with every tensor-core sum in fp16, which is twice as
// fast as fp32 on GeForce. Scores: parts of 64 columns, summed in fp32 (|q.k| < 500 in these networks, and the parts
// keep them nearly as exact as fp32 sums). P V: parts of a tile of keys with P <= 1/8, so |V| < 8000 cannot overflow.
#include "tensor_core.h"

namespace {

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void ldmatrix(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_addr(p)));
}
__device__ __forceinline__ void ldmatrix_t(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_addr(p)));
}
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ uint32_t pack(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ void add_part(float* sum, uint32_t* part) {  // and clear it
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float2 v = __half22float2(*reinterpret_cast<__half2*>(&part[i]));
        sum[2 * i] += v.x;
        sum[2 * i + 1] += v.y;
        part[i] = 0;
    }
}
// Rows of D halves, their 16-byte chunks swapped by row so that ldmatrix meets no bank twice.
template <int D>
__device__ __forceinline__ __half* chunk(__half* tile, int row, int c) {
    return tile + row * D + ((c ^ (row & 7)) << 3);
}

template <int DV>
__device__ __forceinline__ void attend(const __half* __restrict__ q, const __half* __restrict__ k,
                                       const __half* __restrict__ v, __half* __restrict__ o, int64_t qb, int64_t vb,
                                       int64_t vn, int nq, int nk) {
    constexpr int THREADS = 128, D = 256, BM = 64, BN = DV > 64 ? 32 : 64, NT = BN / 8, CV = DV / 8;
    __shared__ __align__(128) __half smem[BN * (D + DV)];  // a tile of K, then of V; Q lies there first
    __half* const vs = smem + BN * D;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, b = blockIdx.y, q0 = blockIdx.x * BM;
    q += b * qb;
    k += int64_t(b) * nk * D;
    v += b * vb;
    o += int64_t(b) * nq * DV;

#pragma unroll
    for (int i = 0; i < BM * D / 8 / THREADS; ++i) {
        const int c = tid + i * THREADS, row = q0 + c / 32;
        cp16(chunk<D>(smem, c / 32, c % 32), q + int64_t(min(row, nq - 1)) * D + c % 32 * 8, row < nq);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();
    uint32_t qf[16][4];
#pragma unroll
    for (int s = 0; s < 16; ++s) ldmatrix(qf[s], chunk<D>(smem, warp * 16 + (lane & 15), s * 2 + (lane >> 4)));
    __syncthreads();

    auto load_keys = [&](int tile) {
#pragma unroll
        for (int i = 0; i < BN * D / 8 / THREADS; ++i) {
            const int c = tid + i * THREADS, row = tile * BN + c / 32;
            cp16(chunk<D>(smem, c / 32, c % 32), k + int64_t(min(row, nk - 1)) * D + c % 32 * 8, row < nk);
        }
        cp_commit();
    };
    auto load_values = [&](int tile) {
#pragma unroll
        for (int i = 0; i < BN * CV / THREADS; ++i) {
            const int c = tid + i * THREADS, row = tile * BN + c / CV;
            cp16(chunk<DV>(vs, c / CV, c % CV), v + min(row, nk - 1) * vn + c % CV * 8, row < nk);
        }
        cp_commit();
    };

    // of rows lane / 4 and lane / 4 + 8 of the warp's 16: the largest score, the sum of P, the output
    float top[2] = {-1e30f, -1e30f}, total[2] = {}, out[CV][4] = {};
    const int tiles = (nk + BN - 1) / BN;
    load_keys(0);
    for (int t = 0; t < tiles; ++t) {
        cp_wait<0>();
        __syncthreads();
        load_values(t);
        float s[NT][4] = {};
        uint32_t part[NT][2] = {};
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t kf[4];
                ldmatrix(kf, chunk<D>(smem, n * 8 + (lane & 7), 4 * j + (lane >> 3)));
                mma16816(part[n], qf[2 * j], kf[0], kf[1]);
                mma16816(part[n], qf[2 * j + 1], kf[2], kf[3]);
                if (j & 1) add_part(s[n], part[n]);
            }
        cp_wait<0>();
        __syncthreads();
        if (t + 1 < tiles) load_keys(t + 1);

        constexpr float SCALE = 1.4426950408889634f / 16.f;  // log2(e) / sqrt(256): powers of 2 below
        if ((t + 1) * BN > nk)
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int key = t * BN + n * 8 + 2 * (lane & 3);
                if (key >= nk) s[n][0] = s[n][2] = -INFINITY;
                if (key + 1 >= nk) s[n][1] = s[n][3] = -INFINITY;
            }
        uint32_t p[NT / 2][4];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float most = -INFINITY;
#pragma unroll
            for (int n = 0; n < NT; ++n) most = fmaxf(most, fmaxf(s[n][2 * r], s[n][2 * r + 1]));
            most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 1));
            most = fmaxf(top[r], fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 2)) * SCALE);
            const float fade = ex2(top[r] - most);
            top[r] = most;
            total[r] *= fade;
#pragma unroll
            for (int u = 0; u < CV; ++u) {
                out[u][2 * r] *= fade;
                out[u][2 * r + 1] *= fade;
            }
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const float p0 = ex2(s[n][2 * r] * SCALE - most - 3.f), p1 = ex2(s[n][2 * r + 1] * SCALE - most - 3.f);
                total[r] += p0 + p1;
                p[n / 2][n % 2 * 2 + r] = pack(p0, p1);
            }
        }
#pragma unroll
        for (int u = 0; u < CV; u += 2) {
            uint32_t pv[2][2] = {};
#pragma unroll
            for (int n = 0; n < NT / 2; ++n) {
                uint32_t vf[4];
                ldmatrix_t(vf, chunk<DV>(vs, n * 16 + (lane >> 3 & 1) * 8 + (lane & 7), u + (lane >> 4)));
                mma16816(pv[0], p[n], vf[0], vf[1]);
                mma16816(pv[1], p[n], vf[2], vf[3]);
            }
            add_part(out[u], pv[0]);
            add_part(out[u + 1], pv[1]);
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        float sum = total[r];
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        const float inv = 1.f / sum;
        const int row = q0 + warp * 16 + r * 8 + (lane >> 2);
        if (row < nq)
#pragma unroll
            for (int u = 0; u < CV; ++u)
                *reinterpret_cast<uint32_t*>(o + int64_t(row) * DV + u * 8 + 2 * (lane & 3)) =
                    pack(out[u][2 * r] * inv, out[u][2 * r + 1] * inv);
    }
}

}  // namespace

// Dense Q [nq, 256] per image (qb: 0 or its stride), K [nk, 256] and O [nq, DV]; V by image (vb) and row (vn) strides.
// Grid (blocks of 64 queries, images).
#define ATTEND(DV)                                                                                                     \
    extern "C" __global__ void __launch_bounds__(128, 2)                                                               \
        attend##DV(const __half* q, const __half* k, const __half* v, __half* o, int64_t qb, int64_t vb, int64_t vn,   \
                   int nq, int nk) {                                                                                   \
        attend<DV>(q, k, v, o, qb, vb, vn, nq, nk);                                                                    \
    }
ATTEND(64)
ATTEND(256)
