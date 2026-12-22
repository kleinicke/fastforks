// Flash attention forward for head dimension 64 or 40 with fp16-accumulate tensor-core products (FastForks).
// Each 64-key partial P V accumulates in fp16 (mma.m16n8k16.f16, twice the fp32-accumulate rate on GeForce; P <= 1);
// S = Q K^T accumulates in fp32 (flash64s_*) or in fp16 (flash64_*: only for inputs whose raw scores stay far below
// the fp16 range: SD2.1 UNets reach |q.k| ~ 3e5, which overflows to inf/NaN, and the fp16 spacing of large scores is
// already coarse in softmax units). The running maximum, the softmax sums and the output O stay fp32 (O gets the
// partial after every 64-key tile). Layout [batch, head, token, DH] with arbitrary batch/head/token strides, head dim
// contiguous. Head dim 40 (SD1/2 UNets' first level) runs natively: Q K^T over 48 (3 k-steps, the 8 padding columns
// zero in shared memory), P V over 5 n8 tiles, no padded copies in global memory.
#include <cuda_fp16.h>
#include <stdint.h>

namespace {

constexpr int D = 64;       // shared-memory row width (halves); head dims below 64 use the first columns
constexpr int BN = 64;      // keys per tile
constexpr int THREADS = 128;  // 4 warps

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool valid) {
    int n = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(dst)), "l"(src), "r"(n));
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }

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

// D(fp16) = A(16x16) * B(16x8) + C(fp16)
__device__ __forceinline__ void mma16816(uint32_t& d0, uint32_t& d1, const uint32_t a[4], uint32_t b0, uint32_t b1,
                                         uint32_t c0, uint32_t c1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%9};\n"
                 : "=r"(d0), "=r"(d1)
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(c0), "r"(c1));
}

// D(fp32) = A(16x16) * B(16x8) + D
__device__ __forceinline__ void mma16816_f32(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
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

// Tile rows of RS halves. RS = 64: 16-byte chunks XOR-swizzled by row so ldmatrix is conflict free. RS = 96 (12
// chunks, a row stride of 16 banks): rows r and r + 1 sit 16 banks apart, so XOR-ing (r >> 1) & 3 into the chunk's
// place within its group of 4 spreads 8 rows of one chunk over all banks (and fills the 48 KiB of static shared memory
// exactly). Other wide head dims (72, 80): rows padded to an odd number of chunks (88 halves = 11).
template <int RS>
__device__ __forceinline__ __half* tile_ptr(__half* base, int row, int chunk) {
    if constexpr (RS == D)
        return base + row * D + ((chunk ^ (row & 7)) << 3);
    else if constexpr (RS == 96)
        return base + row * RS + ((chunk ^ ((row >> 1) & 3)) << 3);
    else
        return base + row * RS + (chunk << 3);
}

// RP 1: a decomposed relative-position bias is added to the scores, bias[i][j] = relh[i][j / kwid] + relw[i][j % kwid]
// (rs: relh, relw (b, h, n) strides; both tables fp16 with the table width last; kwid and ww even).
// RP 2: BEiT's bias table per head, h[head * rs[0] + entry]: token 0 is the class token, the others a grid kwid wide;
// (2 rows - 1)(2 kwid - 1) entries by the offset query - key, then class -> any, any -> class, class -> class.
struct Rel {
    const __half* h;
    const __half* w;
    const int64_t* rs;
    int kwid;
};

template <int DH, int MT, int RP, bool S32>
__device__ __forceinline__ void flash(const __half* __restrict__ q, const __half* __restrict__ k,
                                      const __half* __restrict__ v, __half* __restrict__ o, const int64_t* st, int nq,
                                      int nk, float scale_log2, Rel rel = Rel{nullptr, nullptr, nullptr, 1}) {
    constexpr int BM = 4 * 16 * MT;
    constexpr int KS = (DH + 15) / 16;  // Q K^T k-steps of 16
    constexpr int CQ = 2 * KS;          // Q / K chunks of 8 halves read by the k-steps (the ones past DH are zero)
    constexpr int RS = DH <= D ? D : DH == 96 ? 96 : 8 * (CQ | 1);  // shared-memory row stride (halves)
    static_assert(DH % 8 == 0 && RS >= 8 * CQ, "head dim: multiple of 8");
    static_assert(2 * 2 * BN * RS * 2 <= 48 * 1024, "K/V stages fit the static shared memory");
    constexpr int CV = DH / 8;          // chunks per row in global memory (= P V n8 tiles)
    __shared__ __align__(128) __half smem[2 * 2 * BN * RS];  // 2 stages x (K, V); Q aliases it at the start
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
    int center[MT][2];  // RP 2: a query row's entry for the key at grid (0, 0); -1: the class token
    const int span = 2 * rel.kwid - 1, last = RP == 2 ? (2 * ((nk - 1) / rel.kwid) - 1) * span : 0;
    const unsigned per_row = 0xffffffffu / unsigned(rel.kwid) + 1;  // x / kwid = umulhi(x, per_row)
    if constexpr (RP == 1) {
        rh += b * rel.rs[0] + h * rel.rs[1];
        rw += b * rel.rs[3] + h * rel.rs[4];
        rhn = rel.rs[2];
        rwn = rel.rs[5];
    } else if constexpr (RP == 2) {
        rh += h * rel.rs[0];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                int cell = min(q0 + warp * 16 * MT + mt * 16 + (lane >> 2) + 8 * r, nq - 1) - 1;
                center[mt][r] = cell < 0 ? -1 : cell + cell / rel.kwid * (rel.kwid - 1) + last / 2;
            }
        }
    }

    // Q tile -> smem (aliased) -> register fragments
    for (int i = tid; i < BM * CQ; i += THREADS) {
        int r = i / CQ, c = i - r * CQ;
        bool ok = q0 + r < nq && c < CV;
        cp_async16(tile_ptr<RS>(smem, r, c), q + (int64_t)(ok ? q0 + r : 0) * sq + (ok ? c : 0) * 8, ok);
    }
    cp_commit();
    cp_wait_all();
    __syncthreads();
    uint32_t qf[MT][KS][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            int row = warp * 16 * MT + mt * 16 + (lane & 15);
            ldmatrix_x4(qf[mt][ks][0], qf[mt][ks][1], qf[mt][ks][2], qf[mt][ks][3],
                        tile_ptr<RS>(smem, row, ks * 2 + (lane >> 4)));
        }
    __syncthreads();
    if constexpr (CQ > CV)  // K columns DH..16 * KS of both stages stay zero (the loads below never write them)
        for (int i = tid; i < 2 * BN * (CQ - CV); i += THREADS) {
            int r = i / (CQ - CV), c = CV + i - r * (CQ - CV);
            *reinterpret_cast<uint4*>(tile_ptr<RS>(smem + (r / BN) * 2 * BN * RS, r % BN, c)) = make_uint4(0, 0, 0, 0);
        }

    auto load_kv = [&](int tile, int stage) {
        __half* ks_ = smem + stage * 2 * BN * RS;
        __half* vs_ = ks_ + BN * RS;
        for (int i = tid; i < BN * CV; i += THREADS) {
            int r = i / CV, c = i - r * CV;
            int key = tile * BN + r;
            bool ok = key < nk;
            int64_t kk = ok ? key : 0;
            cp_async16(tile_ptr<RS>(ks_, r, c), k + kk * sk + c * 8, ok);
            cp_async16(tile_ptr<RS>(vs_, r, c), v + kk * sv + c * 8, ok);
        }
        cp_commit();
    };

    float oacc[MT][CV][4];
    float m[MT][2], l[MT][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        m[mt][0] = m[mt][1] = -1e30f;
        l[mt][0] = l[mt][1] = 0.f;
#pragma unroll
        for (int dn = 0; dn < CV; ++dn)
            oacc[mt][dn][0] = oacc[mt][dn][1] = oacc[mt][dn][2] = oacc[mt][dn][3] = 0.f;
    }

    const int ntiles = (nk + BN - 1) / BN;
    load_kv(0, 0);
    for (int t = 0; t < ntiles; ++t) {
        cp_wait_all();
        __syncthreads();
        if (t + 1 < ntiles) load_kv(t + 1, (t + 1) & 1);
        const __half* ks_ = smem + (t & 1) * 2 * BN * RS;
        const __half* vs_ = ks_ + BN * RS;

        uint32_t s[MT][8][2];   // fp16 scores (half2 pairs: row, row + 8)
        float s32[MT][8][4];    // fp32 scores (S32)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                s[mt][nt][0] = s[mt][nt][1] = 0;
                s32[mt][nt][0] = s32[mt][nt][1] = s32[mt][nt][2] = s32[mt][nt][3] = 0.f;
            }
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
            for (int j = 0; j < KS / 2; ++j) {
                uint32_t b0, b1, b2, b3;
                int row = nt * 8 + (lane & 7);
                ldmatrix_x4(b0, b1, b2, b3, tile_ptr<RS>(const_cast<__half*>(ks_), row, 4 * j + (lane >> 3)));
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    if constexpr (S32) {
                        mma16816_f32(s32[mt][nt], qf[mt][2 * j], b0, b1);
                        mma16816_f32(s32[mt][nt], qf[mt][2 * j + 1], b2, b3);
                    } else {
                        mma16816(s[mt][nt][0], s[mt][nt][1], qf[mt][2 * j], b0, b1, s[mt][nt][0], s[mt][nt][1]);
                        mma16816(s[mt][nt][0], s[mt][nt][1], qf[mt][2 * j + 1], b2, b3, s[mt][nt][0], s[mt][nt][1]);
                    }
                }
            }
            if constexpr (KS & 1) {  // last k-step alone (head dim 40: columns 32..47)
                uint32_t b0, b1;
                int row = nt * 8 + (lane & 7);
                ldmatrix_x2(b0, b1, tile_ptr<RS>(const_cast<__half*>(ks_), row, 2 * (KS - 1) + ((lane >> 3) & 1)));
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    if constexpr (S32)
                        mma16816_f32(s32[mt][nt], qf[mt][KS - 1], b0, b1);
                    else
                        mma16816(s[mt][nt][0], s[mt][nt][1], qf[mt][KS - 1], b0, b1, s[mt][nt][0], s[mt][nt][1]);
                }
            }
        }

        // online softmax in fp32
        uint32_t pf[MT][8][2];
        float alpha[MT][2];
        const bool tail = (t + 1) * BN > nk;
        constexpr float LOG2E = 1.4426950408889634f;
        int offset[8][2];  // RP 2: a key's distance in the table from grid (0, 0); -1: the class token
        if constexpr (RP == 2) {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                int cell = min(t * BN + i / 2 * 8 + 2 * (lane & 3) + i % 2, nk - 1) - 1;
                offset[i / 2][i % 2] = cell < 0 ? -1 : cell + int(__umulhi(unsigned(cell), per_row)) * (rel.kwid - 1);
            }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            float mx[2] = {m[mt][0], m[mt][1]};
            float sv_[8][4];
            int64_t rowA = 0, rowB = 0;
            if constexpr (RP == 1) {
                int ra = q0 + warp * 16 * MT + mt * 16 + (lane >> 2);
                rowA = min(ra, nq - 1);
                rowB = min(ra + 8, nq - 1);
            }
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float2 a, c;
                if constexpr (S32) {
                    a = make_float2(s32[mt][nt][0], s32[mt][nt][1]);
                    c = make_float2(s32[mt][nt][2], s32[mt][nt][3]);
                } else {
                    a = unpack_half2(s[mt][nt][0]);
                    c = unpack_half2(s[mt][nt][1]);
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
                } else if constexpr (RP == 2) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int from = center[mt][i >> 1], to = offset[nt][i & 1];
                        int entry = from < 0 ? (to < 0 ? last + 2 : last) : to < 0 ? last + 1 : from - to;
                        sv_[nt][i] += __half2float(rh[entry]) * LOG2E;
                    }
                }
                if (tail) {
                    int key = t * BN + nt * 8 + 2 * (lane & 3);
                    if (key >= nk) sv_[nt][0] = sv_[nt][2] = -1e30f;
                    if (key + 1 >= nk) sv_[nt][1] = sv_[nt][3] = -1e30f;
                }
                mx[0] = fmaxf(mx[0], fmaxf(sv_[nt][0], sv_[nt][1]));
                mx[1] = fmaxf(mx[1], fmaxf(sv_[nt][2], sv_[nt][3]));
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 1));
                mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 2));
                alpha[mt][r] = ex2(m[mt][r] - mx[r]);
                m[mt][r] = mx[r];
                l[mt][r] *= alpha[mt][r];
            }
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float p0 = ex2(sv_[nt][0] - mx[0]), p1 = ex2(sv_[nt][1] - mx[0]);
                float p2 = ex2(sv_[nt][2] - mx[1]), p3 = ex2(sv_[nt][3] - mx[1]);
                l[mt][0] += p0 + p1;
                l[mt][1] += p2 + p3;
                pf[mt][nt][0] = pack_half2(p0, p1);
                pf[mt][nt][1] = pack_half2(p2, p3);
            }
        }

        // O = O * alpha + P V (fp16 partial over this tile)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int dn = 0; dn < CV; ++dn) {
                oacc[mt][dn][0] *= alpha[mt][0];
                oacc[mt][dn][1] *= alpha[mt][0];
                oacc[mt][dn][2] *= alpha[mt][1];
                oacc[mt][dn][3] *= alpha[mt][1];
            }
#pragma unroll
        for (int j = 0; j < CV / 2; ++j) {  // pairs of d n-tiles
            uint32_t part[MT][2][2];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) part[mt][0][0] = part[mt][0][1] = part[mt][1][0] = part[mt][1][1] = 0;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint32_t b0, b1, b2, b3;
                int mat = lane >> 3;
                int row = kk * 16 + (mat & 1) * 8 + (lane & 7);
                ldmatrix_x4_t(b0, b1, b2, b3, tile_ptr<RS>(const_cast<__half*>(vs_), row, 2 * j + (mat >> 1)));
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    uint32_t a[4] = {pf[mt][2 * kk][0], pf[mt][2 * kk][1], pf[mt][2 * kk + 1][0],
                                     pf[mt][2 * kk + 1][1]};
                    mma16816(part[mt][0][0], part[mt][0][1], a, b0, b1, part[mt][0][0], part[mt][0][1]);
                    mma16816(part[mt][1][0], part[mt][1][1], a, b2, b3, part[mt][1][0], part[mt][1][1]);
                }
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    float2 a = unpack_half2(part[mt][u][0]), c = unpack_half2(part[mt][u][1]);
                    float* oa = oacc[mt][2 * j + u];
                    oa[0] += a.x;
                    oa[1] += a.y;
                    oa[2] += c.x;
                    oa[3] += c.y;
                }
        }
        if constexpr (CV & 1) {  // last d n-tile alone (head dim 40: columns 32..39)
            uint32_t part[MT][2];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) part[mt][0] = part[mt][1] = 0;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint32_t b0, b1;
                int row = kk * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
                ldmatrix_x2_t(b0, b1, tile_ptr<RS>(const_cast<__half*>(vs_), row, CV - 1));
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    uint32_t a[4] = {pf[mt][2 * kk][0], pf[mt][2 * kk][1], pf[mt][2 * kk + 1][0],
                                     pf[mt][2 * kk + 1][1]};
                    mma16816(part[mt][0], part[mt][1], a, b0, b1, part[mt][0], part[mt][1]);
                }
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                float2 a = unpack_half2(part[mt][0]), c = unpack_half2(part[mt][1]);
                float* oa = oacc[mt][CV - 1];
                oa[0] += a.x;
                oa[1] += a.y;
                oa[2] += c.x;
                oa[3] += c.y;
            }
        }
    }

    // finalize
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        float inv[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float sum = l[mt][r];
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            inv[r] = 1.f / sum;
        }
        int row0 = q0 + warp * 16 * MT + mt * 16 + (lane >> 2);
#pragma unroll
        for (int dn = 0; dn < CV; ++dn) {
            int col = dn * 8 + 2 * (lane & 3);
            if (row0 < nq)
                *reinterpret_cast<uint32_t*>(o + (int64_t)row0 * so + col) =
                    pack_half2(oacc[mt][dn][0] * inv[0], oacc[mt][dn][1] * inv[0]);
            if (row0 + 8 < nq)
                *reinterpret_cast<uint32_t*>(o + (int64_t)(row0 + 8) * so + col) =
                    pack_half2(oacc[mt][dn][2] * inv[1], oacc[mt][dn][3] * inv[1]);
        }
    }
}

}  // namespace

// st: q (b, h, n), k (b, h, n), v (b, h, n), o (b, h, n) strides in elements; flash{d}s_*: fp32 scores
extern "C" __global__ void __launch_bounds__(128)
    flash64_m1(const __half* q, const __half* k, const __half* v, __half* o, int64_t qb, int64_t qh, int64_t qn,
               int64_t kb, int64_t kh, int64_t kn, int64_t vb, int64_t vh, int64_t vn, int64_t ob, int64_t oh,
               int64_t on, int nq, int nk, float scale_log2) {
    const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};
    flash<64, 1, false, false>(q, k, v, o, st, nq, nk, scale_log2);
}

extern "C" __global__ void __launch_bounds__(128)
    flash64_m2(const __half* q, const __half* k, const __half* v, __half* o, int64_t qb, int64_t qh, int64_t qn,
               int64_t kb, int64_t kh, int64_t kn, int64_t vb, int64_t vh, int64_t vn, int64_t ob, int64_t oh,
               int64_t on, int nq, int nk, float scale_log2) {
    const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};
    flash<64, 2, false, false>(q, k, v, o, st, nq, nk, scale_log2);
}

extern "C" __global__ void __launch_bounds__(128)
    flash64s_m1(const __half* q, const __half* k, const __half* v, __half* o, int64_t qb, int64_t qh, int64_t qn,
               int64_t kb, int64_t kh, int64_t kn, int64_t vb, int64_t vh, int64_t vn, int64_t ob, int64_t oh,
               int64_t on, int nq, int nk, float scale_log2) {
    const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};
    flash<64, 1, false, true>(q, k, v, o, st, nq, nk, scale_log2);
}

extern "C" __global__ void __launch_bounds__(128)
    flash64s_m2(const __half* q, const __half* k, const __half* v, __half* o, int64_t qb, int64_t qh, int64_t qn,
               int64_t kb, int64_t kh, int64_t kn, int64_t vb, int64_t vh, int64_t vn, int64_t ob, int64_t oh,
               int64_t on, int nq, int nk, float scale_log2) {
    const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};
    flash<64, 2, false, true>(q, k, v, o, st, nq, nk, scale_log2);
}

extern "C" __global__ void __launch_bounds__(128)
    flash64_rp_m1(const __half* q, const __half* k, const __half* v, __half* o, const __half* relh, const __half* relw,
                  int64_t qb, int64_t qh, int64_t qn, int64_t kb, int64_t kh, int64_t kn, int64_t vb, int64_t vh,
                  int64_t vn, int64_t ob, int64_t oh, int64_t on, int64_t hb, int64_t hh_, int64_t hn, int64_t wb,
                  int64_t wh, int64_t wn, int nq, int nk, float scale_log2, int kwid) {
    const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};
    const int64_t rs[6] = {hb, hh_, hn, wb, wh, wn};
    flash<64, 1, true, false>(q, k, v, o, st, nq, nk, scale_log2, Rel{relh, relw, rs, kwid});
}

extern "C" __global__ void __launch_bounds__(128)
    flash64_rp_m2(const __half* q, const __half* k, const __half* v, __half* o, const __half* relh, const __half* relw,
                  int64_t qb, int64_t qh, int64_t qn, int64_t kb, int64_t kh, int64_t kn, int64_t vb, int64_t vh,
                  int64_t vn, int64_t ob, int64_t oh, int64_t on, int64_t hb, int64_t hh_, int64_t hn, int64_t wb,
                  int64_t wh, int64_t wn, int nq, int nk, float scale_log2, int kwid) {
    const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};
    const int64_t rs[6] = {hb, hh_, hn, wb, wh, wn};
    flash<64, 2, true, false>(q, k, v, o, st, nq, nk, scale_log2, Rel{relh, relw, rs, kwid});
}

extern "C" __global__ void __launch_bounds__(128)
    flash64s_rp_m1(const __half* q, const __half* k, const __half* v, __half* o, const __half* relh, const __half* relw,
                  int64_t qb, int64_t qh, int64_t qn, int64_t kb, int64_t kh, int64_t kn, int64_t vb, int64_t vh,
                  int64_t vn, int64_t ob, int64_t oh, int64_t on, int64_t hb, int64_t hh_, int64_t hn, int64_t wb,
                  int64_t wh, int64_t wn, int nq, int nk, float scale_log2, int kwid) {
    const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};
    const int64_t rs[6] = {hb, hh_, hn, wb, wh, wn};
    flash<64, 1, true, true>(q, k, v, o, st, nq, nk, scale_log2, Rel{relh, relw, rs, kwid});
}

extern "C" __global__ void __launch_bounds__(128)
    flash64s_rp_m2(const __half* q, const __half* k, const __half* v, __half* o, const __half* relh, const __half* relw,
                  int64_t qb, int64_t qh, int64_t qn, int64_t kb, int64_t kh, int64_t kn, int64_t vb, int64_t vh,
                  int64_t vn, int64_t ob, int64_t oh, int64_t on, int64_t hb, int64_t hh_, int64_t hn, int64_t wb,
                  int64_t wh, int64_t wn, int nq, int nk, float scale_log2, int kwid) {
    const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};
    const int64_t rs[6] = {hb, hh_, hn, wb, wh, wn};
    flash<64, 2, true, true>(q, k, v, o, st, nq, nk, scale_log2, Rel{relh, relw, rs, kwid});
}

extern "C" __global__ void __launch_bounds__(128)
    flash64s_table_m2(const __half* q, const __half* k, const __half* v, __half* o, const __half* table, int64_t qb,
                      int64_t qh, int64_t qn, int64_t kb, int64_t kh, int64_t kn, int64_t vb, int64_t vh, int64_t vn,
                      int64_t ob, int64_t oh, int64_t on, int64_t th, int nq, int nk, float scale_log2, int kwid) {
    const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};
    flash<64, 2, 2, true>(q, k, v, o, st, nq, nk, scale_log2, Rel{table, nullptr, &th, kwid});
}

extern "C" __global__ void __launch_bounds__(128)
    flash40_m1(const __half* q, const __half* k, const __half* v, __half* o, int64_t qb, int64_t qh, int64_t qn,
               int64_t kb, int64_t kh, int64_t kn, int64_t vb, int64_t vh, int64_t vn, int64_t ob, int64_t oh,
               int64_t on, int nq, int nk, float scale_log2) {
    const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};
    flash<40, 1, false, false>(q, k, v, o, st, nq, nk, scale_log2);
}

extern "C" __global__ void __launch_bounds__(128)
    flash40s_m1(const __half* q, const __half* k, const __half* v, __half* o, int64_t qb, int64_t qh, int64_t qn,
               int64_t kb, int64_t kh, int64_t kn, int64_t vb, int64_t vh, int64_t vn, int64_t ob, int64_t oh,
               int64_t on, int nq, int nk, float scale_log2) {
    const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};
    flash<40, 1, false, true>(q, k, v, o, st, nq, nk, scale_log2);
}

extern "C" __global__ void __launch_bounds__(128)
    flash40_m2(const __half* q, const __half* k, const __half* v, __half* o, int64_t qb, int64_t qh, int64_t qn,
               int64_t kb, int64_t kh, int64_t kn, int64_t vb, int64_t vh, int64_t vn, int64_t ob, int64_t oh,
               int64_t on, int nq, int nk, float scale_log2) {
    const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};
    flash<40, 2, false, false>(q, k, v, o, st, nq, nk, scale_log2);
}

extern "C" __global__ void __launch_bounds__(128)
    flash40s_m2(const __half* q, const __half* k, const __half* v, __half* o, int64_t qb, int64_t qh, int64_t qn,
               int64_t kb, int64_t kh, int64_t kn, int64_t vb, int64_t vh, int64_t vn, int64_t ob, int64_t oh,
               int64_t on, int nq, int nk, float scale_log2) {
    const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};
    flash<40, 2, false, true>(q, k, v, o, st, nq, nk, scale_log2);
}

extern "C" __global__ void __launch_bounds__(128)
    flash80_m1(const __half* q, const __half* k, const __half* v, __half* o, int64_t qb, int64_t qh, int64_t qn,
               int64_t kb, int64_t kh, int64_t kn, int64_t vb, int64_t vh, int64_t vn, int64_t ob, int64_t oh,
               int64_t on, int nq, int nk, float scale_log2) {
    const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};
    flash<80, 1, false, false>(q, k, v, o, st, nq, nk, scale_log2);
}

extern "C" __global__ void __launch_bounds__(128)
    flash80s_m1(const __half* q, const __half* k, const __half* v, __half* o, int64_t qb, int64_t qh, int64_t qn,
               int64_t kb, int64_t kh, int64_t kn, int64_t vb, int64_t vh, int64_t vn, int64_t ob, int64_t oh,
               int64_t on, int nq, int nk, float scale_log2) {
    const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};
    flash<80, 1, false, true>(q, k, v, o, st, nq, nk, scale_log2);
}

extern "C" __global__ void __launch_bounds__(128)
    flash80_m2(const __half* q, const __half* k, const __half* v, __half* o, int64_t qb, int64_t qh, int64_t qn,
               int64_t kb, int64_t kh, int64_t kn, int64_t vb, int64_t vh, int64_t vn, int64_t ob, int64_t oh,
               int64_t on, int nq, int nk, float scale_log2) {
    const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};
    flash<80, 2, false, false>(q, k, v, o, st, nq, nk, scale_log2);
}

extern "C" __global__ void __launch_bounds__(128)
    flash80s_m2(const __half* q, const __half* k, const __half* v, __half* o, int64_t qb, int64_t qh, int64_t qn,
               int64_t kb, int64_t kh, int64_t kn, int64_t vb, int64_t vh, int64_t vn, int64_t ob, int64_t oh,
               int64_t on, int nq, int nk, float scale_log2) {
    const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};
    flash<80, 2, false, true>(q, k, v, o, st, nq, nk, scale_log2);
}

extern "C" __global__ void __launch_bounds__(128)
    flash72_m1(const __half* q, const __half* k, const __half* v, __half* o, int64_t qb, int64_t qh, int64_t qn,
               int64_t kb, int64_t kh, int64_t kn, int64_t vb, int64_t vh, int64_t vn, int64_t ob, int64_t oh,
               int64_t on, int nq, int nk, float scale_log2) {
    const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};
    flash<72, 1, false, false>(q, k, v, o, st, nq, nk, scale_log2);
}

extern "C" __global__ void __launch_bounds__(128)
    flash72s_m1(const __half* q, const __half* k, const __half* v, __half* o, int64_t qb, int64_t qh, int64_t qn,
               int64_t kb, int64_t kh, int64_t kn, int64_t vb, int64_t vh, int64_t vn, int64_t ob, int64_t oh,
               int64_t on, int nq, int nk, float scale_log2) {
    const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};
    flash<72, 1, false, true>(q, k, v, o, st, nq, nk, scale_log2);
}

extern "C" __global__ void __launch_bounds__(128)
    flash72_m2(const __half* q, const __half* k, const __half* v, __half* o, int64_t qb, int64_t qh, int64_t qn,
               int64_t kb, int64_t kh, int64_t kn, int64_t vb, int64_t vh, int64_t vn, int64_t ob, int64_t oh,
               int64_t on, int nq, int nk, float scale_log2) {
    const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};
    flash<72, 2, false, false>(q, k, v, o, st, nq, nk, scale_log2);
}

extern "C" __global__ void __launch_bounds__(128)
    flash72s_m2(const __half* q, const __half* k, const __half* v, __half* o, int64_t qb, int64_t qh, int64_t qn,
               int64_t kb, int64_t kh, int64_t kn, int64_t vb, int64_t vh, int64_t vn, int64_t ob, int64_t oh,
               int64_t on, int nq, int nk, float scale_log2) {
    const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};
    flash<72, 2, false, true>(q, k, v, o, st, nq, nk, scale_log2);
}

extern "C" __global__ void __launch_bounds__(128)
    flash96_m1(const __half* q, const __half* k, const __half* v, __half* o, int64_t qb, int64_t qh, int64_t qn,
               int64_t kb, int64_t kh, int64_t kn, int64_t vb, int64_t vh, int64_t vn, int64_t ob, int64_t oh,
               int64_t on, int nq, int nk, float scale_log2) {
    const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};
    flash<96, 1, false, false>(q, k, v, o, st, nq, nk, scale_log2);
}

extern "C" __global__ void __launch_bounds__(128)
    flash96s_m1(const __half* q, const __half* k, const __half* v, __half* o, int64_t qb, int64_t qh, int64_t qn,
               int64_t kb, int64_t kh, int64_t kn, int64_t vb, int64_t vh, int64_t vn, int64_t ob, int64_t oh,
               int64_t on, int nq, int nk, float scale_log2) {
    const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};
    flash<96, 1, false, true>(q, k, v, o, st, nq, nk, scale_log2);
}

extern "C" __global__ void __launch_bounds__(128)
    flash96_m2(const __half* q, const __half* k, const __half* v, __half* o, int64_t qb, int64_t qh, int64_t qn,
               int64_t kb, int64_t kh, int64_t kn, int64_t vb, int64_t vh, int64_t vn, int64_t ob, int64_t oh,
               int64_t on, int nq, int nk, float scale_log2) {
    const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};
    flash<96, 2, false, false>(q, k, v, o, st, nq, nk, scale_log2);
}

extern "C" __global__ void __launch_bounds__(128)
    flash96s_m2(const __half* q, const __half* k, const __half* v, __half* o, int64_t qb, int64_t qh, int64_t qn,
               int64_t kb, int64_t kh, int64_t kn, int64_t vb, int64_t vh, int64_t vn, int64_t ob, int64_t oh,
               int64_t on, int nq, int nk, float scale_log2) {
    const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};
    flash<96, 2, false, true>(q, k, v, o, st, nq, nk, scale_log2);
}

extern "C" __global__ void __launch_bounds__(128)
    flash56_m1(const __half* q, const __half* k, const __half* v, __half* o, int64_t qb, int64_t qh, int64_t qn,
               int64_t kb, int64_t kh, int64_t kn, int64_t vb, int64_t vh, int64_t vn, int64_t ob, int64_t oh,
               int64_t on, int nq, int nk, float scale_log2) {
    const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};
    flash<56, 1, false, false>(q, k, v, o, st, nq, nk, scale_log2);
}

extern "C" __global__ void __launch_bounds__(128)
    flash56s_m1(const __half* q, const __half* k, const __half* v, __half* o, int64_t qb, int64_t qh, int64_t qn,
               int64_t kb, int64_t kh, int64_t kn, int64_t vb, int64_t vh, int64_t vn, int64_t ob, int64_t oh,
               int64_t on, int nq, int nk, float scale_log2) {
    const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};
    flash<56, 1, false, true>(q, k, v, o, st, nq, nk, scale_log2);
}

extern "C" __global__ void __launch_bounds__(128)
    flash56_m2(const __half* q, const __half* k, const __half* v, __half* o, int64_t qb, int64_t qh, int64_t qn,
               int64_t kb, int64_t kh, int64_t kn, int64_t vb, int64_t vh, int64_t vn, int64_t ob, int64_t oh,
               int64_t on, int nq, int nk, float scale_log2) {
    const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};
    flash<56, 2, false, false>(q, k, v, o, st, nq, nk, scale_log2);
}

extern "C" __global__ void __launch_bounds__(128)
    flash56s_m2(const __half* q, const __half* k, const __half* v, __half* o, int64_t qb, int64_t qh, int64_t qn,
               int64_t kb, int64_t kh, int64_t kn, int64_t vb, int64_t vh, int64_t vn, int64_t ob, int64_t oh,
               int64_t on, int nq, int nk, float scale_log2) {
    const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};
    flash<56, 2, false, true>(q, k, v, o, st, nq, nk, scale_log2);
}

// Packed variable-length sequences (LightGlue's packed matcher), head dim 64: segment s = blockIdx.z has its queries at
// rows [cu[s], cu[s + 1]) and its keys / values at rows [kstart[s], kstart[s] + klen[s]) of token-major tensors (row
// strides qn / kn / vn / on, head strides qh / kh / vh / oh, in elements). Grid (query blocks of the longest segment,
// heads, segments); a segment without keys is not written.
template <int MT, bool S32>
__device__ __forceinline__ void flash64_varlen(const __half* q, const __half* k, const __half* v, __half* o,
                                               const int* cu, const int* kstart, const int* klen, int64_t qh,
                                               int64_t qn, int64_t kh, int64_t kn, int64_t vh, int64_t vn, int64_t oh,
                                               int64_t on, float scale_log2) {
    const int s = blockIdx.z, q0 = cu[s], nq = cu[s + 1] - q0, k0 = kstart[s], nk = klen[s];
    if (blockIdx.x * 64 * MT >= nq || nk <= 0)  // uniform over the block
        return;
    const int64_t st[12] = {0, qh, qn, 0, kh, kn, 0, vh, vn, 0, oh, on};
    flash<64, MT, false, S32>(q + q0 * qn, k + k0 * kn, v + k0 * vn, o + q0 * on, st, nq, nk, scale_log2);
}

extern "C" __global__ void __launch_bounds__(128)
    varlen64_m1(const __half* q, const __half* k, const __half* v, __half* o, const int* cu, const int* kstart,
        const int* klen, int64_t qh, int64_t qn, int64_t kh, int64_t kn, int64_t vh, int64_t vn, int64_t oh,
        int64_t on, float scale_log2) {
    flash64_varlen<1, false>(q, k, v, o, cu, kstart, klen, qh, qn, kh, kn, vh, vn, oh, on, scale_log2);
}

extern "C" __global__ void __launch_bounds__(128)
    varlen64_m2(const __half* q, const __half* k, const __half* v, __half* o, const int* cu, const int* kstart,
        const int* klen, int64_t qh, int64_t qn, int64_t kh, int64_t kn, int64_t vh, int64_t vn, int64_t oh,
        int64_t on, float scale_log2) {
    flash64_varlen<2, false>(q, k, v, o, cu, kstart, klen, qh, qn, kh, kn, vh, vn, oh, on, scale_log2);
}

extern "C" __global__ void __launch_bounds__(128)
    varlen64s_m1(const __half* q, const __half* k, const __half* v, __half* o, const int* cu, const int* kstart,
        const int* klen, int64_t qh, int64_t qn, int64_t kh, int64_t kn, int64_t vh, int64_t vn, int64_t oh,
        int64_t on, float scale_log2) {
    flash64_varlen<1, true>(q, k, v, o, cu, kstart, klen, qh, qn, kh, kn, vh, vn, oh, on, scale_log2);
}

extern "C" __global__ void __launch_bounds__(128)
    varlen64s_m2(const __half* q, const __half* k, const __half* v, __half* o, const int* cu, const int* kstart,
        const int* klen, int64_t qh, int64_t qn, int64_t kh, int64_t kn, int64_t vh, int64_t vn, int64_t oh,
        int64_t on, float scale_log2) {
    flash64_varlen<2, true>(q, k, v, o, cu, kstart, klen, qh, qn, kh, kn, vh, vn, oh, on, scale_log2);
}
