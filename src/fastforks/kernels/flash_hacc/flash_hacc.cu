// Flash attention forward for head dims of 8 n <= 256 with fp16-accumulate tensor-core products (FastForks).
// Each partial P V over a tile of 64 keys (32 above 192 columns) accumulates in fp16 (mma.m16n8k16.f16, twice the
// fp32-accumulate rate on GeForce) with P <= 1 / 8 (the softmax sum has the same factor), so that no |V| < 8000
// overflows it. With a dense bias (flash*b:
// windows of 49 to 256 keys, where one partial is the whole output) it accumulates in fp32, for at most 5 % more time.
// S = Q K^T accumulates in fp32 (flash*s) or in fp16 (flash64, flash64_rp: only for inputs whose raw scores stay far
// below the fp16 range: SD2.1 UNets reach |q.k| ~ 3e5, which overflows to inf/NaN, and the fp16 spacing of large
// scores is already coarse in softmax units). The running maximum, the softmax sums and the output O stay fp32 (O gets
// the partial after every tile). Layout [batch, head, token, D] with arbitrary batch/head/token strides, head dim
// contiguous. DH is the compiled head dim, `cv` <= DH / 8 the chunks of 8 columns that exist (the others read as zero):
// Q K^T runs over 16 ceil(DH / 16) columns, P V over DH / 8 n8 tiles, no padded copies in global memory.
#include <cuda_fp16.h>
#include <stdint.h>
#include "tensor_core.h"

namespace {

constexpr int THREADS = 128;  // 4 warps

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_addr(p)));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(smem_addr(p)));
}

__device__ __forceinline__ void ldmatrix_x2_t(uint32_t& r0, uint32_t& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(smem_addr(p)));
}

__device__ __forceinline__ void ldmatrix_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_addr(p)));
}

__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t pack_half2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ float2 unpack_half2(uint32_t v) {
    return __half22float2(*reinterpret_cast<__half2*>(&v));
}

// Tile rows of RS halves. RS = 64 n: 16-byte chunks XOR-swizzled by row so ldmatrix is conflict free. RS = 96 (12
// chunks, a row stride of 16 banks): rows r and r + 1 sit 16 banks apart, so XOR-ing (r >> 1) & 3 into the chunk's
// place within its group of 4 spreads 8 rows of one chunk over all banks. Other wide head dims (72, 80): rows padded to an odd number of chunks (88 halves = 11).
constexpr int row_halves(int dh) {
    return dh == 56 || dh % 64 == 0 || dh == 96 ? (dh + 15) / 16 * 16 : 8 * ((dh + 15) / 16 * 2 | 1);
}
__device__ __forceinline__ void add_half4(float o[4], const uint32_t x[2]) {
    const float2 a = unpack_half2(x[0]), c = unpack_half2(x[1]);
    o[0] += a.x;
    o[1] += a.y;
    o[2] += c.x;
    o[3] += c.y;
}

template <int RS>
__device__ __forceinline__ __half* tile_ptr(__half* base, int row, int chunk) {
    if constexpr (RS % 64 == 0)
        return base + row * RS + ((chunk ^ (row & 7)) << 3);
    else if constexpr (RS == 96)
        return base + row * RS + ((chunk ^ ((row >> 1) & 3)) << 3);
    else
        return base + row * RS + (chunk << 3);
}

// RP 1: a decomposed relative-position bias is added to the scores, bias[i][j] = relh[i][j / kwid] + relw[i][j % kwid]
// (rs: relh, relw (b, h, n) strides; both tables fp16 with the table width last; kwid and ww even).
// RP 3: a dense bias h[i][j] ((b, h, n) strides rs, 0 where it broadcasts; rows of ceil(nk / 8) * 8 halves).
// RP 2: BEiT's bias table per head, h[head * rs[0] + entry]: token 0 is the class token, the others a grid kwid wide;
// (2 rows - 1)(2 kwid - 1) entries by the offset query - key, then class -> any, any -> class, class -> class.
struct Rel {
    const __half* h;
    const __half* w;
    const int64_t* rs;
    int kwid;
};

// ONE: shared memory holds one stage of K and V (V_j loads behind Q K_j^T and K_j+1 behind P_j V_j), else two. Wide
// heads are faster with one: their tiles take longer to compute than to load, and fit the static shared memory.
template <int DH, int RP, bool S32>
__device__ __forceinline__ void flash(const __half* __restrict__ q, const __half* __restrict__ k,
                                      const __half* __restrict__ v, __half* __restrict__ o, const int64_t* st, int nq,
                                      int nk, float scale_log2, int cv, Rel rel = Rel{nullptr, nullptr, nullptr, 1}) {
    constexpr bool ONE = DH > 64;
    constexpr int BM = 4 * 16;          // queries of a block: 16 rows a warp
    constexpr int BN = DH > 192 ? 32 : 64;  // keys of a tile
    constexpr int NT = BN / 8;
    constexpr int KS = (DH + 15) / 16;  // Q K^T k-steps of 16
    constexpr int CQ = 2 * KS;          // Q / K chunks of 8 halves read by the k-steps (the ones past DH are zero)
    constexpr int RS = row_halves(DH);
    constexpr int STAGE = 2 * BN * RS;
    static_assert(DH % 8 == 0 && RS >= 8 * CQ, "head dim: multiple of 8");
    static_assert((ONE ? 1 : 2) * STAGE * 2 <= 48 * 1024, "K/V stages fit the static shared memory");
    constexpr int CV = DH / 8;          // chunks per row in global memory (= P V n8 tiles)
    __shared__ __align__(128) __half smem[(ONE ? 1 : 2) * STAGE];  // stages of (K, V); Q aliases it at the start
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int b = blockIdx.z, h = blockIdx.y, q0 = blockIdx.x * BM;
    q += b * st[0] + h * st[1];
    k += b * st[3] + h * st[4];
    v += b * st[6] + h * st[7];
    o += b * st[9] + h * st[10];
    const int64_t sq = st[2], sk = st[5], sv = st[8], so = st[11];
    const __half* rh = rel.h;
    const __half* rw = rel.w;
    int64_t rhn = 0, rwn = 0;
    int center[2];  // RP 2: a query row's entry for the key at grid (0, 0); -1: the class token
    const int span = 2 * rel.kwid - 1, last = RP == 2 ? (2 * ((nk - 1) / rel.kwid) - 1) * span : 0;
    const unsigned per_row = 0xffffffffu / unsigned(rel.kwid) + 1;  // x / kwid = umulhi(x, per_row)
    if constexpr (RP == 1) {
        rh += b * rel.rs[0] + h * rel.rs[1];
        rw += b * rel.rs[3] + h * rel.rs[4];
        rhn = rel.rs[2];
        rwn = rel.rs[5];
    } else if constexpr (RP == 3) {
        rh += b * rel.rs[0] + h * rel.rs[1];
        rhn = rel.rs[2];
    } else if constexpr (RP == 2) {
        rh += h * rel.rs[0];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int cell = min(q0 + warp * 16 + (lane >> 2) + 8 * r, nq - 1) - 1;
            center[r] = cell < 0 ? -1 : cell + cell / rel.kwid * (rel.kwid - 1) + last / 2;
        }
    }

    // Q tile -> smem (aliased) -> register fragments
    for (int i = tid; i < BM * CQ; i += THREADS) {
        int r = i / CQ, c = i - r * CQ;
        bool ok = q0 + r < nq && c < cv;
        cp16(tile_ptr<RS>(smem, r, c), q + (int64_t)(ok ? q0 + r : 0) * sq + (ok ? c : 0) * 8, ok);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();
    uint32_t qf[KS][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
        int row = warp * 16 + (lane & 15);
        ldmatrix_x4(qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3], tile_ptr<RS>(smem, row, ks * 2 + (lane >> 4)));
    }
    __syncthreads();
    if constexpr (CQ > CV)  // K columns DH..16 * KS of both stages stay zero (the loads below never write them)
        for (int i = tid; i < (ONE ? 1 : 2) * BN * (CQ - CV); i += THREADS) {
            int r = i / (CQ - CV), c = CV + i - r * (CQ - CV);
            *reinterpret_cast<uint4*>(tile_ptr<RS>(smem + (r / BN) * STAGE, r % BN, c)) = make_uint4(0, 0, 0, 0);
        }

    // every THREADS-th chunk, its row and column stepped along (i / CV and 64-bit products cost 6-12 % of the kernel)
    auto load = [&](__half* dst, const __half* src, int64_t stride, int tile) {
        const __half* first = src + tile * BN * stride;
        const int step = int(stride), rows = nk - tile * BN;
        int r = tid / CV, c = tid % CV;
#pragma unroll
        for (int i = 0; i < (BN * CV + THREADS - 1) / THREADS; ++i) {
            const bool ok = r < rows && c < cv;
            if (r < BN) cp16(tile_ptr<RS>(dst, r, c), ok ? first + int64_t(r) * step + c * 8 : src, ok);
            r += THREADS / CV;
            c += THREADS % CV;
            if (c >= CV) {
                c -= CV;
                ++r;
            }
        }
    };
    auto stage = [&](int tile) { return smem + (ONE ? 0 : (tile & 1) * STAGE); };

    float oacc[CV][4];
    float m[2], l[2];
    m[0] = m[1] = -1e30f;
    l[0] = l[1] = 0.f;
#pragma unroll
    for (int dn = 0; dn < CV; ++dn)
        oacc[dn][0] = oacc[dn][1] = oacc[dn][2] = oacc[dn][3] = 0.f;

    const int ntiles = (nk + BN - 1) / BN;
    load(stage(0), k, sk, 0);
    if constexpr (!ONE) load(stage(0) + BN * RS, v, sv, 0);
    cp_commit();
    for (int t = 0; t < ntiles; ++t) {
        cp_wait<0>();
        __syncthreads();
        const __half* ks_ = stage(t);
        const __half* vs_ = ks_ + BN * RS;
        if constexpr (ONE) {
            load(stage(t) + BN * RS, v, sv, t);
            cp_commit();
        } else if (t + 1 < ntiles) {
            load(stage(t + 1), k, sk, t + 1);
            load(stage(t + 1) + BN * RS, v, sv, t + 1);
            cp_commit();
        }
        uint32_t s[NT][2];  // fp16 scores (half2 pairs: row, row + 8)
        float s32[NT][4];   // fp32 scores (S32)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            s[nt][0] = s[nt][1] = 0;
            s32[nt][0] = s32[nt][1] = s32[nt][2] = s32[nt][3] = 0.f;
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int j = 0; j < KS / 2; ++j) {
                uint32_t b0, b1, b2, b3;
                int row = nt * 8 + (lane & 7);
                ldmatrix_x4(b0, b1, b2, b3, tile_ptr<RS>(const_cast<__half*>(ks_), row, 4 * j + (lane >> 3)));
                if constexpr (S32) {
                    mma16816(s32[nt], qf[2 * j], b0, b1);
                    mma16816(s32[nt], qf[2 * j + 1], b2, b3);
                } else {
                    mma16816(s[nt], qf[2 * j], b0, b1);
                    mma16816(s[nt], qf[2 * j + 1], b2, b3);
                }
            }
            if constexpr (KS & 1) {  // last k-step alone (head dim 40: columns 32..47)
                uint32_t b0, b1;
                int row = nt * 8 + (lane & 7);
                ldmatrix_x2(b0, b1, tile_ptr<RS>(const_cast<__half*>(ks_), row, 2 * (KS - 1) + ((lane >> 3) & 1)));
                if constexpr (S32)
                    mma16816(s32[nt], qf[KS - 1], b0, b1);
                else
                    mma16816(s[nt], qf[KS - 1], b0, b1);
            }
        }

        if constexpr (ONE) {
            cp_wait<0>();
            __syncthreads();
            if (t + 1 < ntiles) {
                load(stage(t + 1), k, sk, t + 1);
                cp_commit();
            }
        }
        // online softmax in fp32
        uint32_t pf[NT][2];
        float alpha[2];
        const bool tail = (t + 1) * BN > nk;
        constexpr float LOG2E = 1.4426950408889634f;
        int offset[NT][2];  // RP 2: a key's distance in the table from grid (0, 0); -1: the class token
        if constexpr (RP == 2) {
#pragma unroll
            for (int i = 0; i < 2 * NT; ++i) {
                int cell = min(t * BN + i / 2 * 8 + 2 * (lane & 3) + i % 2, nk - 1) - 1;
                offset[i / 2][i % 2] = cell < 0 ? -1 : cell + int(__umulhi(unsigned(cell), per_row)) * (rel.kwid - 1);
            }
        }
        float mx[2] = {m[0], m[1]};
        float sv_[NT][4];
        int64_t rowA = 0, rowB = 0;
        if constexpr (RP == 1 || RP == 3) {
            int ra = q0 + warp * 16 + (lane >> 2);
            rowA = min(ra, nq - 1);
            rowB = min(ra + 8, nq - 1);
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            float2 a, c;
            if constexpr (S32) {
                a = make_float2(s32[nt][0], s32[nt][1]);
                c = make_float2(s32[nt][2], s32[nt][3]);
            } else {
                a = unpack_half2(s[nt][0]);
                c = unpack_half2(s[nt][1]);
            }
            sv_[nt][0] = a.x * scale_log2;
            sv_[nt][1] = a.y * scale_log2;
            sv_[nt][2] = c.x * scale_log2;
            sv_[nt][3] = c.y * scale_log2;
            if constexpr (RP == 1) {
                int key = t * BN + nt * 8 + 2 * (lane & 3);
                key = key < nk ? key : 0;
                int kh = key / rel.kwid, kw = key - kh * rel.kwid;
                float2 wa = __half22float2(*reinterpret_cast<const __half2*>(rw + rowA * rwn + kw));
                float2 wb = __half22float2(*reinterpret_cast<const __half2*>(rw + rowB * rwn + kw));
                float ha = __half2float(rh[rowA * rhn + kh]), hb = __half2float(rh[rowB * rhn + kh]);
                sv_[nt][0] += (ha + wa.x) * LOG2E;
                sv_[nt][1] += (ha + wa.y) * LOG2E;
                sv_[nt][2] += (hb + wb.x) * LOG2E;
                sv_[nt][3] += (hb + wb.y) * LOG2E;
            } else if constexpr (RP == 3) {
                int key = min(t * BN + nt * 8, (nk - 1) / 8 * 8) + 2 * (lane & 3);
                float2 wa = __half22float2(*reinterpret_cast<const __half2*>(rh + rowA * rhn + key));
                float2 wb = __half22float2(*reinterpret_cast<const __half2*>(rh + rowB * rhn + key));
                sv_[nt][0] += wa.x * LOG2E;
                sv_[nt][1] += wa.y * LOG2E;
                sv_[nt][2] += wb.x * LOG2E;
                sv_[nt][3] += wb.y * LOG2E;
            } else if constexpr (RP == 2) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int from = center[i >> 1], to = offset[nt][i & 1];
                    int entry = from < 0 ? (to < 0 ? last + 2 : last) : to < 0 ? last + 1 : from - to;
                    sv_[nt][i] += __half2float(rh[entry]) * LOG2E;
                }
            }
            if (tail) {
                int key = t * BN + nt * 8 + 2 * (lane & 3);
                if (key >= nk) sv_[nt][0] = sv_[nt][2] = -INFINITY;
                if (key + 1 >= nk) sv_[nt][1] = sv_[nt][3] = -INFINITY;
            }
            mx[0] = fmaxf(mx[0], fmaxf(sv_[nt][0], sv_[nt][1]));
            mx[1] = fmaxf(mx[1], fmaxf(sv_[nt][2], sv_[nt][3]));
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 1));
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 2));
            alpha[r] = ex2(m[r] - mx[r]);
            m[r] = mx[r];
            l[r] *= alpha[r];
        }
        const float top[2] = {mx[0] + 3.f, mx[1] + 3.f};
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int r = 0; r < 2; ++r) {
            const float p0 = ex2(sv_[nt][2 * r] - top[r]), p1 = ex2(sv_[nt][2 * r + 1] - top[r]);
            l[r] += p0 + p1;
            pf[nt][r] = pack_half2(p0, p1);
        }

        // O = O * alpha + P V (with a bias directly in fp32, else an fp16 partial over this tile)
#pragma unroll
        for (int dn = 0; dn < CV; ++dn) {
            oacc[dn][0] *= alpha[0];
            oacc[dn][1] *= alpha[0];
            oacc[dn][2] *= alpha[1];
            oacc[dn][3] *= alpha[1];
        }
#pragma unroll
        for (int j = 0; j < CV / 2; ++j) {  // pairs of d n-tiles
            uint32_t part[2][2] = {};
#pragma unroll
            for (int kk = 0; kk < BN / 16; ++kk) {
                uint32_t b0, b1, b2, b3;
                int mat = lane >> 3;
                int row = kk * 16 + (mat & 1) * 8 + (lane & 7);
                ldmatrix_x4_t(b0, b1, b2, b3, tile_ptr<RS>(const_cast<__half*>(vs_), row, 2 * j + (mat >> 1)));
                uint32_t a[4] = {pf[2 * kk][0], pf[2 * kk][1], pf[2 * kk + 1][0], pf[2 * kk + 1][1]};
                if constexpr (RP == 3) {
                    mma16816(oacc[2 * j], a, b0, b1);
                    mma16816(oacc[2 * j + 1], a, b2, b3);
                } else {
                    mma16816(part[0], a, b0, b1);
                    mma16816(part[1], a, b2, b3);
                }
            }
#pragma unroll
            for (int u = 0; u < 2; ++u)
                if constexpr (RP != 3) add_half4(oacc[2 * j + u], part[u]);
        }
        if constexpr (CV & 1) {  // last d n-tile alone (head dim 40: columns 32..39)
            uint32_t part[2] = {};
#pragma unroll
            for (int kk = 0; kk < BN / 16; ++kk) {
                uint32_t b0, b1;
                int row = kk * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
                ldmatrix_x2_t(b0, b1, tile_ptr<RS>(const_cast<__half*>(vs_), row, CV - 1));
                uint32_t a[4] = {pf[2 * kk][0], pf[2 * kk][1], pf[2 * kk + 1][0], pf[2 * kk + 1][1]};
                if constexpr (RP == 3)
                    mma16816(oacc[CV - 1], a, b0, b1);
                else
                    mma16816(part, a, b0, b1);
            }
            if constexpr (RP != 3) add_half4(oacc[CV - 1], part);
        }
    }

    // finalize
    float inv[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        float sum = l[r];
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        inv[r] = sum == 0.f ? 0.f : 1.f / sum;  // every key masked: zeros, as PyTorch
    }
    int row0 = q0 + warp * 16 + (lane >> 2);
#pragma unroll
    for (int dn = 0; dn < CV; ++dn) {
        int col = dn * 8 + 2 * (lane & 3);
        if (row0 < nq && dn < cv)
            *reinterpret_cast<uint32_t*>(o + (int64_t)row0 * so + col) =
                pack_half2(oacc[dn][0] * inv[0], oacc[dn][1] * inv[0]);
        if (row0 + 8 < nq && dn < cv)
            *reinterpret_cast<uint32_t*>(o + (int64_t)(row0 + 8) * so + col) =
                pack_half2(oacc[dn][2] * inv[1], oacc[dn][3] * inv[1]);
    }
}

// Head dim 64 with 128 queries a block: a K / V tile in shared memory serves two m-tiles of 16 rows a warp, 7-10 % faster
// than `flash` once the blocks fill the GPU. The same sums: scores in fp32 (S32) or fp16, P V in fp16 per tile of 64 keys
// with P <= 1 / 8, the rest in fp32. Q, then O on its way out, lie in shared memory next to two stages of K and V.
template <bool S32>
__device__ __forceinline__ void flash_wide(const __half* __restrict__ q, const __half* __restrict__ k,
                                           const __half* __restrict__ v, __half* __restrict__ o, const int64_t* st,
                                           int nq, int nk, float scale_log2) {
    constexpr int RM = 2, BR = 64 * RM, BC = 64, RS = 64;  // m-tiles a warp, queries a block, keys a tile, columns
    __shared__ __align__(128) __half sq[BR * RS];
    __shared__ __align__(128) __half sk[2][BC * RS];
    __shared__ __align__(128) __half sv[2][BC * RS];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int b = blockIdx.z, h = blockIdx.y, q0 = blockIdx.x * BR;
    q += b * st[0] + h * st[1];
    k += b * st[3] + h * st[4];
    v += b * st[6] + h * st[7];
    o += b * st[9] + h * st[10];

#pragma unroll
    for (int i = 0; i < BR * 8 / THREADS; ++i) {
        const int c = tid + i * THREADS, n = q0 + (c >> 3);
        cp16(tile_ptr<RS>(sq, c >> 3, c & 7), q + min(n, nq - 1) * st[2] + (c & 7) * 8, n < nq);
    }
    auto load = [&](int tile) {
#pragma unroll
        for (int i = 0; i < BC * 8 / THREADS; ++i) {
            const int c = tid + i * THREADS, n = tile * BC + (c >> 3);
            const int64_t row = min(n, nk - 1);
            cp16(tile_ptr<RS>(sk[tile & 1], c >> 3, c & 7), k + row * st[5] + (c & 7) * 8, n < nk);
            cp16(tile_ptr<RS>(sv[tile & 1], c >> 3, c & 7), v + row * st[8] + (c & 7) * 8, n < nk);
        }
    };
    load(0);
    cp_commit();

    float m[RM][2], l[RM][2], oacc[RM][8][4];  // rows lane / 4 and lane / 4 + 8 of each m-tile
#pragma unroll
    for (int r = 0; r < RM; ++r) {
        m[r][0] = m[r][1] = -INFINITY;
        l[r][0] = l[r][1] = 0.f;
#pragma unroll
        for (int u = 0; u < 8; ++u) oacc[r][u][0] = oacc[r][u][1] = oacc[r][u][2] = oacc[r][u][3] = 0.f;
    }
    uint32_t qf[RM][4][4];
    const int ntiles = (nk + BC - 1) / BC;
    for (int t = 0; t < ntiles; ++t) {
        cp_wait<0>();
        __syncthreads();
        if (t == 0) {
#pragma unroll
            for (int r = 0; r < RM; ++r)
#pragma unroll
                for (int kk = 0; kk < 4; ++kk)
                    ldmatrix_x4(qf[r][kk][0], qf[r][kk][1], qf[r][kk][2], qf[r][kk][3],
                                tile_ptr<RS>(sq, (warp * RM + r) * 16 + (lane & 15), kk * 2 + (lane >> 4)));
        }
        if (t + 1 < ntiles) load(t + 1);
        cp_commit();

        // S = Q K^T: 8 n-tiles of 8 keys
        float s[RM][8][4];
        uint32_t sh[RM][8][2];
#pragma unroll
        for (int r = 0; r < RM; ++r)
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                s[r][n][0] = s[r][n][1] = s[r][n][2] = s[r][n][3] = 0.f;
                sh[r][n][0] = sh[r][n][1] = 0u;
            }
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
            for (int n = 0; n < 8; n += 2) {
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3,
                            tile_ptr<RS>(sk[t & 1], (n + (lane >> 4)) * 8 + (lane & 7), kk * 2 + ((lane >> 3) & 1)));
#pragma unroll
                for (int r = 0; r < RM; ++r) {
                    if constexpr (S32) {
                        mma16816(s[r][n], qf[r][kk], b0, b1);
                        mma16816(s[r][n + 1], qf[r][kk], b2, b3);
                    } else {
                        mma16816(sh[r][n], qf[r][kk], b0, b1);
                        mma16816(sh[r][n + 1], qf[r][kk], b2, b3);
                    }
                }
            }
        if constexpr (!S32)
#pragma unroll
            for (int r = 0; r < RM; ++r)
#pragma unroll
                for (int n = 0; n < 8; ++n) add_half4(s[r][n], sh[r][n]);
        if ((t + 1) * BC > nk)
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int key = t * BC + n * 8 + (lane & 3) * 2;
#pragma unroll
                for (int r = 0; r < RM; ++r) {
                    if (key >= nk) s[r][n][0] = s[r][n][2] = -INFINITY;
                    if (key + 1 >= nk) s[r][n][1] = s[r][n][3] = -INFINITY;
                }
            }

        // online softmax in fp32
        uint32_t pf[RM][4][4];
#pragma unroll
        for (int r = 0; r < RM; ++r)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float mx = -INFINITY;
#pragma unroll
                for (int n = 0; n < 8; ++n) mx = fmaxf(mx, fmaxf(s[r][n][2 * i], s[r][n][2 * i + 1]));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                const float top = fmaxf(m[r][i], mx * scale_log2), alpha = ex2(m[r][i] - top);
                m[r][i] = top;
                float sum = 0.f;
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    const float p0 = ex2(fmaf(s[r][n][2 * i], scale_log2, -3.f - top));
                    const float p1 = ex2(fmaf(s[r][n][2 * i + 1], scale_log2, -3.f - top));
                    sum += p0 + p1;
                    pf[r][n >> 1][(n & 1) * 2 + i] = pack_half2(p0, p1);
                }
                l[r][i] = l[r][i] * alpha + sum;
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    oacc[r][u][2 * i] *= alpha;
                    oacc[r][u][2 * i + 1] *= alpha;
                }
            }

        // O += P V
        uint32_t part[RM][8][2] = {};
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
            for (int u = 0; u < 8; u += 2) {
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4_t(b0, b1, b2, b3,
                              tile_ptr<RS>(sv[t & 1], kk * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), u + (lane >> 4)));
#pragma unroll
                for (int r = 0; r < RM; ++r) {
                    mma16816(part[r][u], pf[r][kk], b0, b1);
                    mma16816(part[r][u + 1], pf[r][kk], b2, b3);
                }
            }
#pragma unroll
        for (int r = 0; r < RM; ++r)
#pragma unroll
            for (int u = 0; u < 8; ++u) add_half4(oacc[r][u], part[r][u]);
    }

    // O / l through shared memory: 16-byte stores
    __syncthreads();
#pragma unroll
    for (int r = 0; r < RM; ++r)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float sum = l[r][i];
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            const float inv = 1.f / sum;
            const int row = (warp * RM + r) * 16 + i * 8 + (lane >> 2);
#pragma unroll
            for (int u = 0; u < 8; ++u)
                *reinterpret_cast<uint32_t*>(tile_ptr<RS>(sq, row, u) + (lane & 3) * 2) =
                    pack_half2(oacc[r][u][2 * i] * inv, oacc[r][u][2 * i + 1] * inv);
        }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < BR * 8 / THREADS; ++i) {
        const int c = tid + i * THREADS, n = q0 + (c >> 3);
        if (n < nq)
            *reinterpret_cast<uint4*>(o + n * st[11] + (c & 7) * 8) =
                *reinterpret_cast<const uint4*>(tile_ptr<RS>(sq, c >> 3, c & 7));
    }
}

}  // namespace

// (batch, head, row) strides of q, k, v and o; cv: the 8-column chunks a row has, at most the compiled DH / 8
#define ARGS                                                                                                          \
    const __half *q, const __half *k, const __half *v, __half *o, int64_t qb, int64_t qh, int64_t qn, int64_t kb,     \
        int64_t kh, int64_t kn, int64_t vb, int64_t vh, int64_t vn, int64_t ob, int64_t oh, int64_t on, int nq,       \
        int nk, float scale_log2, int cv
#define RUN(DH, RP, S32, ...)                                                                                         \
    const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};                                          \
    flash<DH, RP, S32>(q, k, v, o, st, nq, nk, scale_log2, cv, ##__VA_ARGS__)

// flash{d}s: fp32 scores, flash64: fp16 scores, flash{d}b: fp32 scores plus a dense bias.
// Three blocks a SM: 5-10 % faster than one or two (the compiler takes the registers of two blocks if it may); above
// 128 columns three spill registers.
#define PLAIN(DH)                                                                                                     \
    extern "C" __global__ void __launch_bounds__(128, DH > 128 ? 2 : 3) flash##DH##s(ARGS) { RUN(DH, 0, true); }      \
    extern "C" __global__ void __launch_bounds__(128, DH > 128 ? 2 : 3)                                               \
        flash##DH##b(ARGS, const __half* bias, int64_t bb, int64_t bh, int64_t bn) {                                  \
        const int64_t rs[3] = {bb, bh, bn};                                                                           \
        RUN(DH, 3, true, Rel{bias, nullptr, rs, 1});                                                                  \
    }
PLAIN(8) PLAIN(32) PLAIN(40) PLAIN(48) PLAIN(56) PLAIN(64) PLAIN(72) PLAIN(80) PLAIN(96) PLAIN(128) PLAIN(192)
PLAIN(256)
extern "C" __global__ void __launch_bounds__(128, 3) flash64(ARGS) { RUN(64, 0, false); }

// flash64w, flash64ws: the same with 128 queries a block
#define WIDE(NAME, S32)                                                                                               \
    extern "C" __global__ void __launch_bounds__(128) NAME(ARGS) {                                                    \
        const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};                                      \
        flash_wide<S32>(q, k, v, o, st, nq, nk, scale_log2);                                                          \
    }
WIDE(flash64w, false) WIDE(flash64ws, true)

#define RELATIVE(NAME, S32)                                                                                           \
    extern "C" __global__ void __launch_bounds__(128, 3)                                                              \
        NAME(ARGS, const __half* relh, const __half* relw, int64_t hb, int64_t hh, int64_t hn, int64_t wb,            \
             int64_t wh, int64_t wn, int kwid) {                                                                      \
        const int64_t rs[6] = {hb, hh, hn, wb, wh, wn};                                                               \
        RUN(64, 1, S32, Rel{relh, relw, rs, kwid});                                                                   \
    }
RELATIVE(flash64_rp, false) RELATIVE(flash64s_rp, true)

extern "C" __global__ void __launch_bounds__(128, 3)
    flash64s_table(ARGS, const __half* table, int64_t th, int kwid) {
    RUN(64, 2, true, Rel{table, nullptr, &th, kwid});
}

// Packed variable-length sequences (LightGlue's packed matcher), head dim 64: segment s = blockIdx.z has its queries at
// rows [cu[s], cu[s + 1]) and its keys / values at rows [kstart[s], kstart[s] + klen[s]) of token-major tensors (row
// strides qn / kn / vn / on, head strides qh / kh / vh / oh, in elements). Grid (query blocks of the longest segment,
// heads, segments); a segment without keys is not written.
extern "C" __global__ void __launch_bounds__(128, 3)
    varlen64s(const __half* q, const __half* k, const __half* v, __half* o, const int* cu, const int* kstart,
              const int* klen, int64_t qh, int64_t qn, int64_t kh, int64_t kn, int64_t vh, int64_t vn, int64_t oh,
              int64_t on, float scale_log2) {
    const int s = blockIdx.z, q0 = cu[s], nq = cu[s + 1] - q0, k0 = kstart[s], nk = klen[s];
    if (blockIdx.x * 64 >= nq || nk <= 0) return;  // uniform over the block
    const int64_t st[12] = {0, qh, qn, 0, kh, kn, 0, vh, vn, 0, oh, on};
    flash<64, 0, true>(q + q0 * qn, k + k0 * kn, v + k0 * vn, o + q0 * on, st, nq, nk, scale_log2, 8);
}
