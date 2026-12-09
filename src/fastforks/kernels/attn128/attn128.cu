// attn128: flash attention for head dim 128 (no mask), fp16 in / out. O = softmax(scale * Q K^T) V, one pass over the
// keys in 64-key tiles with an online softmax (fp32 max / sum). The scores accumulate in fp32; each tile's P V partial
// either accumulates in fp32 (`f32`) or runs as fp16 mma from zero and is added to the fp32 output (`hacc`: GeForce
// GPUs run fp16-accumulate mma at twice the fp32-accumulate rate; a 64-key partial of P in [0, 1] stays well inside
// fp16's range). Shared memory: one K and one V tile (32 KiB); V_j loads behind Q K_j^T and K_j+1 behind P_j V_j.
#include <cuda_fp16.h>
#include <stdint.h>

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// 16-byte async copy; src_bytes = 0 zero-fills the destination (rows past the end)
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait0() { asm volatile("cp.async.wait_group 0;\n" ::); }
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
// D(f32) = A * B + C(f32), m16n8k16
__device__ __forceinline__ void mma_f32(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// D(f16) = A * B + C(f16), m16n8k16
__device__ __forceinline__ void mma_f16(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ float2 unpack_h2(uint32_t x) { return __half22float2(*reinterpret_cast<__half2*>(&x)); }
__device__ __forceinline__ float fast_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

constexpr int D = 128, BM = 64, BN = 64, THREADS = 128;  // 4 warps x 16 query rows, 64-key tiles
#define NEG_INF __int_as_float(0xff800000)

// swizzled [rows][128] fp16 tile: 16 chunks of 16 B per row, chunk XOR (row & 7) -> conflict-free ldmatrix
__device__ __forceinline__ int swz(int row, int chunk) { return row * D + ((chunk ^ (row & 7)) << 3); }

// rows [r0, r0 + 64) of a [L, 128] matrix with row stride rs into a swizzled tile; rows >= L are zero-filled
__device__ __forceinline__ void load_tile(__half* s, const __half* g, int r0, int L, int rs, int tid) {
#pragma unroll
    for (int i = 0; i < BN * D / 8 / THREADS; ++i) {
        const int c = tid + i * THREADS, row = c >> 4, ch = c & 15, gr = r0 + row;
        const bool ok = gr < L;
        cp_async16(smem_u32(s + swz(row, ch)), g + (long long)(ok ? gr : 0) * rs + ch * 8, ok ? 16 : 0);
    }
}

// q: element (bh, i, d) at q[bh * qb + i * qr + d] (e.g. MultiheadAttention's [L, B * nH, 128] projections), the same
// for k, v and o. Grid (ceil(Lq / 64), B * nH).
template <bool HACC, int SK>
__device__ __forceinline__ void attn128_impl(const __half* __restrict__ q, const __half* __restrict__ k,
                                             const __half* __restrict__ v, __half* __restrict__ o, int Lq, int Lk, int qb,
                                             int qr, int kb, int kr, int vb, int vr, int ob, int orow, float scale_log2) {
    __shared__ __align__(128) __half sK[BN * D];
    __shared__ __align__(128) __half sV[BN * D];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int m0 = blockIdx.x * BM;
    const long long bh = blockIdx.y;
    q += bh * qb;
    k += bh * kb;
    v += bh * vb;
    o += bh * ob;
    load_tile(sV, q, m0, Lq, qr, tid);  // Q staged in the V tile
    load_tile(sK, k, 0, Lk, kr, tid);
    cp_async_commit();
    cp_async_wait0();
    __syncthreads();
    uint32_t qa[8][4];
#pragma unroll
    for (int kk = 0; kk < 8; ++kk)
        ldsm_x4(smem_u32(sV + swz(warp * 16 + (lane & 15), kk * 2 + (lane >> 4))), qa[kk][0], qa[kk][1], qa[kk][2],
                qa[kk][3]);

    const int qd = lane & 3;
    float m_a = NEG_INF, m_b = NEG_INF, l_a = 0.f, l_b = 0.f;
    float acc[16][4];
#pragma unroll
    for (int u = 0; u < 16; ++u) acc[u][0] = acc[u][1] = acc[u][2] = acc[u][3] = 0.f;

    const int nt = (Lk + BN - 1) / BN;
    for (int j = 0; j < nt; ++j) {
        cp_async_wait0();
        __syncthreads();  // K_j landed; every warp is done with P_j-1 V_j-1 (and the Q fragments): V_j may load
        load_tile(sV, v, j * BN, Lk, vr, tid);
        cp_async_commit();
        float s[8][4];
#pragma unroll
        for (int t = 0; t < 8; ++t) s[t][0] = s[t][1] = s[t][2] = s[t][3] = 0.f;
        if constexpr (SK == 0) {
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
#pragma unroll
                for (int t = 0; t < 8; t += 2) {
                    uint32_t b0, b1, b2, b3;
                    ldsm_x4(smem_u32(sK + swz((t + (lane >> 4)) * 8 + (lane & 7), kk * 2 + ((lane >> 3) & 1))), b0, b1,
                            b2, b3);
                    mma_f32(s[t], qa[kk], b0, b1);
                    mma_f32(s[t + 1], qa[kk], b2, b3);
                }
            }
        } else {  // fp16-accumulate partials over SK 16-dim steps, summed in fp32
#pragma unroll
            for (int k0 = 0; k0 < 8; k0 += SK) {
                uint32_t sh[8][2];
#pragma unroll
                for (int t = 0; t < 8; ++t) sh[t][0] = sh[t][1] = 0u;
#pragma unroll
                for (int kk = k0; kk < k0 + SK; ++kk) {
#pragma unroll
                    for (int t = 0; t < 8; t += 2) {
                        uint32_t b0, b1, b2, b3;
                        ldsm_x4(smem_u32(sK + swz((t + (lane >> 4)) * 8 + (lane & 7), kk * 2 + ((lane >> 3) & 1))), b0,
                                b1, b2, b3);
                        mma_f16(sh[t], qa[kk], b0, b1);
                        mma_f16(sh[t + 1], qa[kk], b2, b3);
                    }
                }
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const float2 x0 = unpack_h2(sh[t][0]), x1 = unpack_h2(sh[t][1]);
                    s[t][0] += x0.x;
                    s[t][1] += x0.y;
                    s[t][2] += x1.x;
                    s[t][3] += x1.y;
                }
            }
        }
        cp_async_wait0();
        __syncthreads();  // V_j landed; every warp is done with K_j: K_j+1 may load
        if (j + 1 < nt) {
            load_tile(sK, k, (j + 1) * BN, Lk, kr, tid);
            cp_async_commit();
        }
        if ((j + 1) * BN > Lk) {  // keys past the end
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int col = j * BN + t * 8 + qd * 2;
                if (col >= Lk) s[t][0] = s[t][2] = NEG_INF;
                if (col + 1 >= Lk) s[t][1] = s[t][3] = NEG_INF;
            }
        }
        float mx_a = m_a, mx_b = m_b;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            mx_a = fmaxf(mx_a, fmaxf(s[t][0], s[t][1]));
            mx_b = fmaxf(mx_b, fmaxf(s[t][2], s[t][3]));
        }
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 1));
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 2));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 1));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 2));
        // every row has a key in the first tile (Lk >= 1), so the new maxima are finite; exp2(-inf) = 0 at j = 0
        const float al_a = fast_exp2((m_a - mx_a) * scale_log2), al_b = fast_exp2((m_b - mx_b) * scale_log2);
        m_a = mx_a;
        m_b = mx_b;
        l_a *= al_a;
        l_b *= al_b;
#pragma unroll
        for (int u = 0; u < 16; ++u) {
            acc[u][0] *= al_a;
            acc[u][1] *= al_a;
            acc[u][2] *= al_b;
            acc[u][3] *= al_b;
        }
        const float c_a = m_a * scale_log2, c_b = m_b * scale_log2;
        uint32_t pf[4][4];
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float p0 = fast_exp2(fmaf(s[t][0], scale_log2, -c_a)), p1 = fast_exp2(fmaf(s[t][1], scale_log2, -c_a));
            const float p2 = fast_exp2(fmaf(s[t][2], scale_log2, -c_b)), p3 = fast_exp2(fmaf(s[t][3], scale_log2, -c_b));
            l_a += p0 + p1;
            l_b += p2 + p3;
            pf[t >> 1][(t & 1) * 2 + 0] = pack_h2(p0, p1);
            pf[t >> 1][(t & 1) * 2 + 1] = pack_h2(p2, p3);
        }
#pragma unroll
        for (int u = 0; u < 16; u += 2) {
            uint32_t h0[2] = {0u, 0u}, h1[2] = {0u, 0u};
#pragma unroll
            for (int kc = 0; kc < 4; ++kc) {
                uint32_t b0, b1, b2, b3;
                ldsm_x4_t(smem_u32(sV + swz(kc * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, u + (lane >> 4))), b0, b1, b2,
                          b3);
                if constexpr (HACC) {
                    mma_f16(h0, pf[kc], b0, b1);
                    mma_f16(h1, pf[kc], b2, b3);
                } else {
                    mma_f32(acc[u], pf[kc], b0, b1);
                    mma_f32(acc[u + 1], pf[kc], b2, b3);
                }
            }
            if constexpr (HACC) {
                const float2 x0 = unpack_h2(h0[0]), x1 = unpack_h2(h0[1]), y0 = unpack_h2(h1[0]), y1 = unpack_h2(h1[1]);
                acc[u][0] += x0.x;
                acc[u][1] += x0.y;
                acc[u][2] += x1.x;
                acc[u][3] += x1.y;
                acc[u + 1][0] += y0.x;
                acc[u + 1][1] += y0.y;
                acc[u + 1][2] += y1.x;
                acc[u + 1][3] += y1.y;
            }
        }
    }
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 1);
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 2);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 1);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 2);
    const float ia = 1.f / l_a, ib = 1.f / l_b;
    // stage the warp's 16 output rows in its rows of the K tile (no warp reads K after the last tile's second barrier
    // and no K_j+1 load follows), then 16-byte stores
    const int ra = warp * 16 + (lane >> 2), rb = ra + 8;
#pragma unroll
    for (int u = 0; u < 16; ++u) {
        *reinterpret_cast<uint32_t*>(sK + swz(ra, u) + qd * 2) = pack_h2(acc[u][0] * ia, acc[u][1] * ia);
        *reinterpret_cast<uint32_t*>(sK + swz(rb, u) + qd * 2) = pack_h2(acc[u][2] * ib, acc[u][3] * ib);
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = lane + i * 32, row = warp * 16 + (idx >> 4), ch = idx & 15;
        if (m0 + row < Lq)
            *reinterpret_cast<uint4*>(o + (long long)(m0 + row) * orow + ch * 8) =
                *reinterpret_cast<const uint4*>(sK + swz(row, ch));
    }
}

#define ATTN128(NAME, HACC, SK, MINB)                                                                                         \
    extern "C" __global__ void __launch_bounds__(THREADS, MINB)                                                           \
        NAME(const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,                    \
             __half* __restrict__ o, int Lq, int Lk, int qb, int qr, int kb, int kr, int vb, int vr, int ob, int orow,    \
             float scale_log2) {                                                                                          \
        attn128_impl<HACC, SK>(q, k, v, o, Lq, Lk, qb, qr, kb, kr, vb, vr, ob, orow, scale_log2);                             \
    }

// 168 registers, 3 CTAs / SM. Kept: fp32 scores + fp16-accumulate P V partials (mb1.log, Lq 16384 x Lk 5376: SDPA
// 1150 us, all-fp32 1106 us, this 783 us; fp16 scores (SK = 2 / 8) 737 / 686 us at 9-17x the mean error).
ATTN128(attn128_hacc, true, 0, 3)
