// flash80: flash attention forward for head_dim 80 (VC = 10 chunks of 8 dims) and 72 (VC = 9: the last chunk is zero),
// fp16 in / out, any N (tails masked), no mask. Schedule of fastbb `flash64_*` (FlashAttention-2): CTA = 4 warps x (16 * RM)
// query rows, 64-key K / V tiles double-buffered with cp.async; tiles are padded to 88 halves a row (176 B, conflict-free
// ldmatrix without a swizzle). Q is read into registers once and its smem aliases the second K / V buffer (and, at the
// end, the O staging), so a CTA needs 45 056 B of static shared memory and two CTAs fit one SM.
// QK16 / PV16: fp16-accumulate mma for S = Q K^T (at most 80 products) / one 64-key block of P V; running O, row max and
// row sums stay fp32.
// Q, K, V, O: element (b, n, h, d) at ptr[b * sb + n * sn + h * sh + d], strides in elements, multiples of 8.
#include <cuda_fp16.h>
#include <stdint.h>

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
    int n = valid ? 16 : 0;  // src-size 0 -> zero fill
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(n));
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
__device__ __forceinline__ void mma_f16(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f32(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ float2 unpack_h2(uint32_t u) { return __half22float2(*reinterpret_cast<__half2*>(&u)); }
__device__ __forceinline__ float fast_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

constexpr int LD = 88;        // halves per smem row: 80 dims + 8 pad
constexpr int DC = 10;        // 16-byte chunks per padded row
constexpr int KK = 5;         // k-steps of 16 dims
constexpr int NU = 10;        // n-tiles of 8 output dims
constexpr int TILE = 64 * LD; // halves of one 64-row tile

template <int RM, int VC, bool QK16, bool PV16>
__device__ __forceinline__ void flash80_impl(const __half* __restrict__ q, const __half* __restrict__ k,
                                             const __half* __restrict__ v, __half* __restrict__ o, int N, int H,
                                             long long qsb, int qsn, int qsh, long long ksb, int ksn, int ksh,
                                             long long vsb, int vsn, int vsh, long long osb, int osn, int osh,
                                             float scale_log2) {
    constexpr int BR = 64 * RM;
    __shared__ __align__(128) __half sm[4 * TILE];  // K0, V0, K1, V1; Q / O staging over K1, V1
    __half* sQ = sm + 2 * TILE;
    auto sK = [&](int buf) { return sm + buf * 2 * TILE; };
    auto sV = [&](int buf) { return sm + buf * 2 * TILE + TILE; };

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int bh = blockIdx.y, b = bh / H, h = bh - b * H;
    const int q0 = blockIdx.x * BR;
    const __half* qb = q + b * qsb + (long long)h * qsh;
    const __half* kb = k + b * ksb + (long long)h * ksh;
    const __half* vb = v + b * vsb + (long long)h * vsh;

#pragma unroll
    for (int i = 0; i < BR * DC / 128; ++i) {
        int c = tid + i * 128, row = c / DC, ch = c - row * DC;
        int n = q0 + row;
        cp_async16(smem_u32(&sQ[row * LD + ch * 8]), qb + (long long)min(n, N - 1) * qsn + ch * 8, n < N && ch < VC);
    }
    auto load_kv = [&](int buf, int k0) {
        __half* dk = sK(buf);
        __half* dv = sV(buf);
#pragma unroll
        for (int i = 0; i < 64 * DC / 128; ++i) {
            int c = tid + i * 128, row = c / DC, ch = c - row * DC;
            int n = k0 + row;
            bool ok = n < N && ch < VC;
            int nn = min(n, N - 1);
            cp_async16(smem_u32(&dk[row * LD + ch * 8]), kb + (long long)nn * ksn + ch * 8, ok);
            cp_async16(smem_u32(&dv[row * LD + ch * 8]), vb + (long long)nn * vsn + ch * 8, ok);
        }
    };
    load_kv(0, 0);
    cp_async_commit();

    float m_r[RM][2], l_r[RM][2];
    float oacc[RM][NU][4];
#pragma unroll
    for (int mi = 0; mi < RM; ++mi) {
        m_r[mi][0] = m_r[mi][1] = -INFINITY;
        l_r[mi][0] = l_r[mi][1] = 0.f;
#pragma unroll
        for (int u = 0; u < NU; ++u) oacc[mi][u][0] = oacc[mi][u][1] = oacc[mi][u][2] = oacc[mi][u][3] = 0.f;
    }
    uint32_t qf[RM][KK][4];

    const int nblk = (N + 63) / 64;
    for (int j = 0; j < nblk; ++j) {
        cp_async_wait0();
        __syncthreads();
        if (j == 0) {
#pragma unroll
            for (int mi = 0; mi < RM; ++mi)
#pragma unroll
                for (int kk = 0; kk < KK; ++kk) {
                    int row = warp * 16 * RM + mi * 16 + (lane & 15);
                    int ch = kk * 2 + (lane >> 4);
                    ldsm_x4(smem_u32(&sQ[row * LD + ch * 8]), qf[mi][kk][0], qf[mi][kk][1], qf[mi][kk][2], qf[mi][kk][3]);
                }
            __syncthreads();  // every warp has read Q before its smem becomes the second K / V buffer
        }
        if (j + 1 < nblk) load_kv((j + 1) & 1, (j + 1) * 64);
        cp_async_commit();
        const __half* K_ = sK(j & 1);
        const __half* V_ = sV(j & 1);

        float s[RM][8][4];
        if (QK16) {
            uint32_t sh[RM][8][2];
#pragma unroll
            for (int mi = 0; mi < RM; ++mi)
#pragma unroll
                for (int t = 0; t < 8; ++t) sh[mi][t][0] = sh[mi][t][1] = 0u;
#pragma unroll
            for (int kk = 0; kk < KK; ++kk)
#pragma unroll
                for (int t = 0; t < 8; t += 2) {
                    uint32_t b0, b1, b2, b3;
                    int row = (t + (lane >> 4)) * 8 + (lane & 7);
                    int ch = kk * 2 + ((lane >> 3) & 1);
                    ldsm_x4(smem_u32(&K_[row * LD + ch * 8]), b0, b1, b2, b3);
#pragma unroll
                    for (int mi = 0; mi < RM; ++mi) {
                        mma_f16(sh[mi][t], qf[mi][kk], b0, b1);
                        mma_f16(sh[mi][t + 1], qf[mi][kk], b2, b3);
                    }
                }
#pragma unroll
            for (int mi = 0; mi < RM; ++mi)
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    float2 a = unpack_h2(sh[mi][t][0]), c = unpack_h2(sh[mi][t][1]);
                    s[mi][t][0] = a.x; s[mi][t][1] = a.y; s[mi][t][2] = c.x; s[mi][t][3] = c.y;
                }
        } else {
#pragma unroll
            for (int mi = 0; mi < RM; ++mi)
#pragma unroll
                for (int t = 0; t < 8; ++t) s[mi][t][0] = s[mi][t][1] = s[mi][t][2] = s[mi][t][3] = 0.f;
#pragma unroll
            for (int kk = 0; kk < KK; ++kk)
#pragma unroll
                for (int t = 0; t < 8; t += 2) {
                    uint32_t b0, b1, b2, b3;
                    int row = (t + (lane >> 4)) * 8 + (lane & 7);
                    int ch = kk * 2 + ((lane >> 3) & 1);
                    ldsm_x4(smem_u32(&K_[row * LD + ch * 8]), b0, b1, b2, b3);
#pragma unroll
                    for (int mi = 0; mi < RM; ++mi) {
                        mma_f32(s[mi][t], qf[mi][kk], b0, b1);
                        mma_f32(s[mi][t + 1], qf[mi][kk], b2, b3);
                    }
                }
        }
        if ((j + 1) * 64 > N) {
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                int key = j * 64 + t * 8 + (lane & 3) * 2;
#pragma unroll
                for (int mi = 0; mi < RM; ++mi) {
                    if (key >= N) s[mi][t][0] = s[mi][t][2] = -INFINITY;
                    if (key + 1 >= N) s[mi][t][1] = s[mi][t][3] = -INFINITY;
                }
            }
        }
        uint32_t pf[RM][4][4];
#pragma unroll
        for (int mi = 0; mi < RM; ++mi) {
            float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                mx0 = fmaxf(mx0, fmaxf(s[mi][t][0], s[mi][t][1]));
                mx1 = fmaxf(mx1, fmaxf(s[mi][t][2], s[mi][t][3]));
            }
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
            float mn0 = fmaxf(m_r[mi][0], mx0 * scale_log2), mn1 = fmaxf(m_r[mi][1], mx1 * scale_log2);
            float c0 = fast_exp2(m_r[mi][0] - mn0), c1 = fast_exp2(m_r[mi][1] - mn1);
            m_r[mi][0] = mn0;
            m_r[mi][1] = mn1;
            float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                float p0 = fast_exp2(fmaf(s[mi][t][0], scale_log2, -mn0));
                float p1 = fast_exp2(fmaf(s[mi][t][1], scale_log2, -mn0));
                float p2 = fast_exp2(fmaf(s[mi][t][2], scale_log2, -mn1));
                float p3 = fast_exp2(fmaf(s[mi][t][3], scale_log2, -mn1));
                sum0 += p0 + p1;
                sum1 += p2 + p3;
                pf[mi][t >> 1][(t & 1) * 2 + 0] = pack_h2(p0, p1);
                pf[mi][t >> 1][(t & 1) * 2 + 1] = pack_h2(p2, p3);
            }
            l_r[mi][0] = l_r[mi][0] * c0 + sum0;
            l_r[mi][1] = l_r[mi][1] * c1 + sum1;
#pragma unroll
            for (int u = 0; u < NU; ++u) {
                oacc[mi][u][0] *= c0; oacc[mi][u][1] *= c0;
                oacc[mi][u][2] *= c1; oacc[mi][u][3] *= c1;
            }
        }
        if (PV16) {
            uint32_t ot[RM][NU][2];
#pragma unroll
            for (int mi = 0; mi < RM; ++mi)
#pragma unroll
                for (int u = 0; u < NU; ++u) ot[mi][u][0] = ot[mi][u][1] = 0u;
#pragma unroll
            for (int kc = 0; kc < 4; ++kc)
#pragma unroll
                for (int u = 0; u < NU; u += 2) {
                    uint32_t b0, b1, b2, b3;
                    int row = kc * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                    int ch = u + (lane >> 4);
                    ldsm_x4_t(smem_u32(&V_[row * LD + ch * 8]), b0, b1, b2, b3);
#pragma unroll
                    for (int mi = 0; mi < RM; ++mi) {
                        mma_f16(ot[mi][u], pf[mi][kc], b0, b1);
                        mma_f16(ot[mi][u + 1], pf[mi][kc], b2, b3);
                    }
                }
#pragma unroll
            for (int mi = 0; mi < RM; ++mi)
#pragma unroll
                for (int u = 0; u < NU; ++u) {
                    float2 a = unpack_h2(ot[mi][u][0]), c = unpack_h2(ot[mi][u][1]);
                    oacc[mi][u][0] += a.x; oacc[mi][u][1] += a.y; oacc[mi][u][2] += c.x; oacc[mi][u][3] += c.y;
                }
        } else {
#pragma unroll
            for (int kc = 0; kc < 4; ++kc)
#pragma unroll
                for (int u = 0; u < NU; u += 2) {
                    uint32_t b0, b1, b2, b3;
                    int row = kc * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                    int ch = u + (lane >> 4);
                    ldsm_x4_t(smem_u32(&V_[row * LD + ch * 8]), b0, b1, b2, b3);
#pragma unroll
                    for (int mi = 0; mi < RM; ++mi) {
                        mma_f32(oacc[mi][u], pf[mi][kc], b0, b1);
                        mma_f32(oacc[mi][u + 1], pf[mi][kc], b2, b3);
                    }
                }
        }
    }
    // epilogue: O / l -> fp16, staged through smem (over K1 / V1) for 16-byte stores
    __syncthreads();
#pragma unroll
    for (int mi = 0; mi < RM; ++mi) {
        float l0 = l_r[mi][0], l1 = l_r[mi][1];
        l0 += __shfl_xor_sync(0xffffffff, l0, 1);
        l0 += __shfl_xor_sync(0xffffffff, l0, 2);
        l1 += __shfl_xor_sync(0xffffffff, l1, 1);
        l1 += __shfl_xor_sync(0xffffffff, l1, 2);
        float i0 = 1.f / l0, i1 = 1.f / l1;
        int r0 = warp * 16 * RM + mi * 16 + (lane >> 2);
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            int col = u * 8 + (lane & 3) * 2;
            *reinterpret_cast<uint32_t*>(&sQ[r0 * LD + col]) = pack_h2(oacc[mi][u][0] * i0, oacc[mi][u][1] * i0);
            *reinterpret_cast<uint32_t*>(&sQ[(r0 + 8) * LD + col]) = pack_h2(oacc[mi][u][2] * i1, oacc[mi][u][3] * i1);
        }
    }
    __syncthreads();
    __half* ob = o + b * osb + (long long)h * osh;
#pragma unroll
    for (int i = 0; i < BR * DC / 128; ++i) {
        int c = tid + i * 128, row = c / DC, ch = c - row * DC;
        int n = q0 + row;
        if (n < N && ch < VC) *reinterpret_cast<uint4*>(ob + (long long)n * osn + ch * 8) = *reinterpret_cast<const uint4*>(&sQ[row * LD + ch * 8]);
    }
}

#define FLASH80_K(D, VC, R, TAG, QK, PV) \
    extern "C" __global__ void __launch_bounds__(128) flash##D##_r##R##_##TAG( \
        const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v, __half* __restrict__ o, \
        int N, int H, long long qsb, int qsn, int qsh, long long ksb, int ksn, int ksh, long long vsb, int vsn, int vsh, \
        long long osb, int osn, int osh, float scale_log2) { \
        flash80_impl<R, VC, QK, PV>(q, k, v, o, N, H, qsb, qsn, qsh, ksb, ksn, ksh, vsb, vsn, vsh, osb, osn, osh, scale_log2); }
#define FLASH80_ALL(D, VC, R) FLASH80_K(D, VC, R, hh, true, true) FLASH80_K(D, VC, R, fh, false, true) FLASH80_K(D, VC, R, ff, false, false)
FLASH80_ALL(80, 10, 1) FLASH80_ALL(80, 10, 2) FLASH80_ALL(72, 9, 1) FLASH80_ALL(72, 9, 2)
