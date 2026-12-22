// swin_mlp: a Swin transformer block's MLP half in one kernel, in place on the fp16 token rows x [M, C]:
//   pre-norm  (SwinIR, HAT, DRCT):  x += fc2(gelu(fc1(LayerNorm(x))))
//   post-norm (Swin2SR, res-post-norm): x += LayerNorm(fc2(gelu(fc1(x))))
// The hidden activations never leave the chip: each 64-row tile runs fc1 in chunks of HC hidden columns, applies
// bias + exact GELU in registers and feeds the chunk straight into fc2 as the A operand (accumulator layout of an
// m16n8 tile pair = A fragment of an m16k16 tile). Unfused (LayerNorm, GEMM, GELU, GEMM, add) the hidden tensor
// (2C wide) is written, read, written and read again: at C = 180 that is 4x the traffic of x itself.
//
// Rounding follows the unfused fp16 module: LayerNorm in fp32 rounded to fp16; fc1 + bias rounded to fp16, GELU in
// fp32 rounded to fp16 (nn.GELU on fp16); fc2 + bias rounded to fp16 (post-norm: its LayerNorm in fp32, rounded);
// the residual add in fp32 rounded to fp16. GEMMs: fc1 accumulates in fp16 over K = C (the `fp16_accumulate` cuBLAS
// GEMM it replaces), fc2 in fp32 (ACC2 = 0) or in fp16 over ACC2 chunks per fp32 add.
//
// Optional residual terms (a1: rows like x, a2: rows of stride lda2 halves (a1 needed), s2; null: none): the residual
// is r16(r16(x + a1) + s2 * a2) instead of x, the rounding of the unfused adds (`a1.add_(x)`, `.add_(a2, alpha=s2)`):
// the attention half's projection and HAT's convolution. gate (null: none): a2 gated per row batch and channel
// first, r16(a2 * gate[row / hw][c]) (HAT's channel attention, `conv * gate`). The residual is summed once at the load and
// written to y, from where the epilogue reads it; y may alias a1 (each element is read before it is written), not x.
//
// Weights are prepared by the caller (swin_mlp.prepare): w1 [HP, CP] fp16 (rows >= H and columns >= C zero), b1 [HP]
// fp32 (zero padded), w2 chunk-major [HP / HC, N2, HC] fp16 (rows >= C zero), b2, gamma, beta [C] fp32. Status: the
// launcher checks C % 4 == 0, C <= CP, x 8-byte aligned and contiguous.
#include <cuda_fp16.h>
#include <stdint.h>

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
// 8-byte async copy; src_bytes = 0 zero-fills
__device__ __forceinline__ void cp_async8(uint32_t dst, const void* src, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait0() { asm volatile("cp.async.wait_group 0;\n" ::); }
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma_f32(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f16(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_h2(__half lo, __half hi) {
    __half2 h = __halves2half2(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ float2 unpack_h2(uint32_t x) { return __half22float2(*reinterpret_cast<__half2*>(&x)); }
__device__ __forceinline__ float r16(float v) { return __half2float(__float2half_rn(v)); }
__device__ __forceinline__ __half gelu16(float v) {  // v: the fp16-rounded linear output
    return __float2half_rn(0.5f * v * (1.f + erff(v * 0.70710678118654752f)));
}

// CP: fc1 K (C rounded up to 16), N2: fc2 output rows (C rounded up to 16), HC: hidden chunk (16 or 32),
// WARPS: 16 rows each (the tile is 16 * WARPS rows), AREG: hold the A fragments of fc1 in registers for every chunk
// (false: reload them from shared memory per chunk, which frees KT * 4 registers for the wide fc2 accumulators)
template <int CP, int N2, int HC, int WARPS, bool POST, int ACC2, bool AREG>
__device__ __forceinline__ void mlp_tile(const __half* __restrict__ x, __half* y, long long M, int C, int HP,
                                         const __half* __restrict__ w1, const float* __restrict__ b1,
                                         const __half* __restrict__ w2, const float* __restrict__ b2,
                                         const float* __restrict__ gam, const float* __restrict__ bet, float eps,
                                         const __half* a1, const __half* a2, int lda2, float s2, const __half* gate,
                                         long long hw) {
    constexpr int BM = 16 * WARPS, THREADS = 32 * WARPS;
    constexpr int SA = CP + 8, SW1 = CP + 8, SW2 = HC + 8;  // row strides (halves): +16 B, conflict-free ldmatrix
    constexpr int NT1 = HC / 8, NT2 = N2 / 8, KT = CP / 16;
    extern __shared__ uint4 smem_raw[];
    __half* sA = reinterpret_cast<__half*>(smem_raw);
    __half* sW1 = sA + BM * SA;           // [2][HC][SW1]
    __half* sW2 = sW1 + 2 * HC * SW1;     // [2][N2][SW2]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const long long row0 = (long long)blockIdx.x * BM;
    const int chunks = HP / HC;

    auto load_chunk = [&](int j, int buf) {
        const __half* g1 = w1 + (long long)j * HC * CP;
        __half* s1 = sW1 + buf * HC * SW1;
        for (int c = tid; c < HC * CP / 8; c += THREADS) {
            const int r = c / (CP / 8), k = c % (CP / 8);
            cp_async16(smem_u32(s1 + r * SW1 + k * 8), g1 + r * CP + k * 8);
        }
        const __half* g2 = w2 + (long long)j * N2 * HC;
        __half* s2 = sW2 + buf * N2 * SW2;
        for (int c = tid; c < N2 * HC / 8; c += THREADS) {
            const int r = c / (HC / 8), k = c % (HC / 8);
            cp_async16(smem_u32(s2 + r * SW2 + k * 8), g2 + r * HC + k * 8);
        }
        cp_async_commit();
    };
    load_chunk(0, 0);

    // this warp's 16 rows of x -> sA (8-byte async copies, rows >= M zero), columns C .. CP - 1 zero
    const int cv = C / 4;
    __half* sw = sA + warp * 16 * SA;
    for (int c = lane; c < 16 * cv; c += 32) {
        const int r = c / cv, q = c % cv;
        const long long gr = row0 + warp * 16 + r;
        const bool ok = gr < M;
        cp_async8(smem_u32(sw + r * SA + 4 * q), x + (ok ? gr : 0) * C + 4 * q, ok ? 8 : 0);
    }
    cp_async_commit();
    for (int c = lane; c < 16 * (CP / 4 - cv); c += 32) {
        const int r = c / (CP / 4 - cv), q = cv + c % (CP / 4 - cv);
        *reinterpret_cast<uint2*>(sw + r * SA + 4 * q) = make_uint2(0u, 0u);
    }
    cp_async_wait0();
    __syncwarp();
    const bool terms = a1 != nullptr;
    if (terms) {  // the residual replaces x in sA and goes to y (rows >= M stay zero)
        constexpr int PF = 8;  // term loads in flight per lane
        for (int c0 = lane; c0 < 16 * cv; c0 += 32 * PF) {
            uint2 av[PF], cvv[PF];
#pragma unroll
            for (int u = 0; u < PF; ++u) {
                const int c = c0 + 32 * u, r = c / cv, q = c % cv;
                const long long gr = row0 + warp * 16 + r;
                const bool ok = c < 16 * cv && gr < M;
                av[u] = ok ? *reinterpret_cast<const uint2*>(a1 + gr * C + 4 * q) : make_uint2(0u, 0u);
                cvv[u] = ok && a2 != nullptr ? *reinterpret_cast<const uint2*>(a2 + gr * lda2 + 4 * q) : make_uint2(0u, 0u);
            }
#pragma unroll
            for (int u = 0; u < PF; ++u) {
                const int c = c0 + 32 * u, r = c / cv, q = c % cv;
                const long long gr = row0 + warp * 16 + r;
                if (c < 16 * cv && gr < M) {
                    uint2* p = reinterpret_cast<uint2*>(sw + r * SA + 4 * q);
                    const float2 xa = unpack_h2(p->x), xb = unpack_h2(p->y);
                    const float2 aa = unpack_h2(av[u].x), ab = unpack_h2(av[u].y);
                    float v[4] = {r16(xa.x + aa.x), r16(xa.y + aa.y), r16(xb.x + ab.x), r16(xb.y + ab.y)};
                    if (a2 != nullptr) {
                        const float2 ca = unpack_h2(cvv[u].x), cb = unpack_h2(cvv[u].y);
                        float t[4] = {ca.x, ca.y, cb.x, cb.y};
                        if (gate != nullptr) {
                            const long long gb = hw >= M ? 0 : gr / hw;
                            const uint2 gv = *reinterpret_cast<const uint2*>(gate + gb * C + 4 * q);
                            const float2 ga = unpack_h2(gv.x), gc = unpack_h2(gv.y);
                            t[0] = r16(t[0] * ga.x), t[1] = r16(t[1] * ga.y), t[2] = r16(t[2] * gc.x), t[3] = r16(t[3] * gc.y);
                        }
                        v[0] = r16(fmaf(s2, t[0], v[0])), v[1] = r16(fmaf(s2, t[1], v[1]));
                        v[2] = r16(fmaf(s2, t[2], v[2])), v[3] = r16(fmaf(s2, t[3], v[3]));
                    }
                    const uint2 o = make_uint2(pack_h2(__float2half_rn(v[0]), __float2half_rn(v[1])),
                                               pack_h2(__float2half_rn(v[2]), __float2half_rn(v[3])));
                    *p = o;
                    *reinterpret_cast<uint2*>(y + gr * C + 4 * q) = o;
                }
            }
        }
        __syncwarp();  // orders the y stores before this warp's epilogue reads them
    }
    if constexpr (!POST) {  // LayerNorm in place, one row per warp step
        constexpr int U = (CP / 4 + 31) / 32;  // 4-column groups per lane
        for (int r = 0; r < 16; ++r) {
            float v[U][4];
            float s = 0.f;
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int q = lane + 32 * u;
                if (q < cv) {
                    const uint2 raw = *reinterpret_cast<const uint2*>(sw + r * SA + 4 * q);
                    const float2 a = unpack_h2(raw.x), b = unpack_h2(raw.y);
                    v[u][0] = a.x, v[u][1] = a.y, v[u][2] = b.x, v[u][3] = b.y;
                } else {
                    v[u][0] = v[u][1] = v[u][2] = v[u][3] = 0.f;
                }
                s += v[u][0] + v[u][1] + v[u][2] + v[u][3];
            }
#pragma unroll
            for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            const float mean = s / C;
            float q2 = 0.f;
#pragma unroll
            for (int u = 0; u < U; ++u)
                if (lane + 32 * u < cv)
#pragma unroll
                    for (int e = 0; e < 4; ++e) q2 += (v[u][e] - mean) * (v[u][e] - mean);
#pragma unroll
            for (int o = 16; o; o >>= 1) q2 += __shfl_xor_sync(0xffffffffu, q2, o);
            const float rstd = rsqrtf(q2 / C + eps);
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int q = lane + 32 * u;
                if (q < cv) {
                    __half o[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        o[e] = __float2half_rn((v[u][e] - mean) * rstd * gam[4 * q + e] + bet[4 * q + e]);
                    *reinterpret_cast<uint2*>(sw + r * SA + 4 * q) = make_uint2(pack_h2(o[0], o[1]), pack_h2(o[2], o[3]));
                }
            }
        }
        __syncwarp();
    }
    // A fragments of the warp's 16 rows, held for every chunk (AREG) or reloaded per chunk
    const uint32_t a_addr = smem_u32(sw + (lane & 15) * SA + (lane >> 4) * 8);
    uint32_t af[AREG ? KT : 1][4];
    if constexpr (AREG) {
#pragma unroll
        for (int kk = 0; kk < KT; ++kk) ldsm_x4(a_addr + kk * 32, af[kk][0], af[kk][1], af[kk][2], af[kk][3]);
    }

    float acc[NT2][4];
    uint32_t acch[ACC2 ? NT2 : 1][2];
#pragma unroll
    for (int n = 0; n < NT2; ++n) {
        acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
        if constexpr (ACC2 != 0) acch[n][0] = acch[n][1] = 0u;
    }
    const int g = lane >> 2, t = lane & 3;
    // ldmatrix lane addresses: A (rows r, k half) / B pairs (n rows of two n8 tiles, k half)
    const int b_n = (lane >> 4) * 8 + (lane & 7), b_k = ((lane >> 3) & 1) * 8;

    for (int j = 0; j < chunks; ++j) {
        const int buf = j & 1;
        cp_async_wait0();
        __syncthreads();
        if (j + 1 < chunks) load_chunk(j + 1, buf ^ 1);
        const __half* s1 = sW1 + buf * HC * SW1;
        const __half* s2 = sW2 + buf * N2 * SW2;

        // fc1 chunk: [16, HC] = A [16, CP] x W1[chunk]^T, fp16 accumulate
        uint32_t h1[NT1][2];
#pragma unroll
        for (int n = 0; n < NT1; ++n) h1[n][0] = h1[n][1] = 0u;
#pragma unroll
        for (int kk = 0; kk < KT; ++kk) {
            const uint32_t* a = af[AREG ? kk : 0];
            if constexpr (!AREG) ldsm_x4(a_addr + kk * 32, af[0][0], af[0][1], af[0][2], af[0][3]);
#pragma unroll
            for (int np = 0; np < NT1 / 2; ++np) {
                uint32_t b0, b1v, b2v, b3;
                ldsm_x4(smem_u32(s1 + (np * 16 + b_n) * SW1 + kk * 16 + b_k), b0, b1v, b2v, b3);
                mma_f16(h1[2 * np], a, b0, b1v);
                mma_f16(h1[2 * np + 1], a, b2v, b3);
            }
        }
        // bias + GELU -> A fragments of fc2 (tile pair 2s, 2s + 1 = k16 step s)
        uint32_t ha[NT1][2];
#pragma unroll
        for (int n = 0; n < NT1; ++n) {
            const int col = j * HC + n * 8 + 2 * t;
            const float bb0 = b1[col], bb1 = b1[col + 1];
            const float2 lo = unpack_h2(h1[n][0]), hi = unpack_h2(h1[n][1]);
            ha[n][0] = pack_h2(gelu16(r16(lo.x + bb0)), gelu16(r16(lo.y + bb1)));
            ha[n][1] = pack_h2(gelu16(r16(hi.x + bb0)), gelu16(r16(hi.y + bb1)));
        }
        // fc2: out [16, N2] += H [16, HC] x W2[:, chunk]^T
#pragma unroll
        for (int s = 0; s < HC / 16; ++s) {
            const uint32_t a[4] = {ha[2 * s][0], ha[2 * s][1], ha[2 * s + 1][0], ha[2 * s + 1][1]};
#pragma unroll
            for (int np = 0; np < NT2 / 2; ++np) {
                uint32_t b0, b1v, b2v, b3;
                ldsm_x4(smem_u32(s2 + (np * 16 + b_n) * SW2 + s * 16 + b_k), b0, b1v, b2v, b3);
                if constexpr (ACC2 != 0) {
                    mma_f16(acch[2 * np], a, b0, b1v);
                    mma_f16(acch[2 * np + 1], a, b2v, b3);
                } else {
                    mma_f32(acc[2 * np], a, b0, b1v);
                    mma_f32(acc[2 * np + 1], a, b2v, b3);
                }
            }
        }
        // fp16 partial sums over ACC2 chunks (k = ACC2 * HC) -> fp32: half-rate-free mma, bounded fp16 rounding
        if constexpr (ACC2 != 0) {
            if ((j + 1) % ACC2 == 0 || j + 1 == chunks) {
#pragma unroll
                for (int n = 0; n < NT2; ++n) {
                    const float2 lo = unpack_h2(acch[n][0]), hi = unpack_h2(acch[n][1]);
                    acc[n][0] += lo.x, acc[n][1] += lo.y, acc[n][2] += hi.x, acc[n][3] += hi.y;
                    acch[n][0] = acch[n][1] = 0u;
                }
            }
        }
    }

    // epilogue: rows g and g + 8 of this warp's 16; thread holds columns n * 8 + 2t, + 1
#pragma unroll
    for (int n = 0; n < NT2; ++n) {
        const int col = n * 8 + 2 * t;
        const bool ok = col < C;
        const float bb0 = ok ? b2[col] : 0.f, bb1 = ok ? b2[col + 1] : 0.f;
        acc[n][0] = ok ? r16(acc[n][0] + bb0) : 0.f;
        acc[n][1] = ok ? r16(acc[n][1] + bb1) : 0.f;
        acc[n][2] = ok ? r16(acc[n][2] + bb0) : 0.f;
        acc[n][3] = ok ? r16(acc[n][3] + bb1) : 0.f;
    }
    if constexpr (POST) {  // LayerNorm over the C columns of rows g / g + 8: spread over the quad's 4 lanes
        float s0 = 0.f, s1v = 0.f;
#pragma unroll
        for (int n = 0; n < NT2; ++n) s0 += acc[n][0] + acc[n][1], s1v += acc[n][2] + acc[n][3];
#pragma unroll
        for (int o = 1; o < 4; o <<= 1) s0 += __shfl_xor_sync(0xffffffffu, s0, o), s1v += __shfl_xor_sync(0xffffffffu, s1v, o);
        const float m0 = s0 / C, m1 = s1v / C;
        float q0 = 0.f, q1 = 0.f;
#pragma unroll
        for (int n = 0; n < NT2; ++n) {
            if (n * 8 + 2 * t < C) {
                q0 += (acc[n][0] - m0) * (acc[n][0] - m0) + (acc[n][1] - m0) * (acc[n][1] - m0);
                q1 += (acc[n][2] - m1) * (acc[n][2] - m1) + (acc[n][3] - m1) * (acc[n][3] - m1);
            }
        }
#pragma unroll
        for (int o = 1; o < 4; o <<= 1) q0 += __shfl_xor_sync(0xffffffffu, q0, o), q1 += __shfl_xor_sync(0xffffffffu, q1, o);
        const float r0 = rsqrtf(q0 / C + eps), r1 = rsqrtf(q1 / C + eps);
#pragma unroll
        for (int n = 0; n < NT2; ++n) {
            const int col = n * 8 + 2 * t;
            if (col < C) {
                acc[n][0] = r16((acc[n][0] - m0) * r0 * gam[col] + bet[col]);
                acc[n][1] = r16((acc[n][1] - m0) * r0 * gam[col + 1] + bet[col + 1]);
                acc[n][2] = r16((acc[n][2] - m1) * r1 * gam[col] + bet[col]);
                acc[n][3] = r16((acc[n][3] - m1) * r1 * gam[col + 1] + bet[col + 1]);
            }
        }
    }
    const __half* res = terms ? y : x;  // y: the summed residual
    const long long ra = row0 + warp * 16 + g, rb2 = ra + 8;
#pragma unroll
    for (int n = 0; n < NT2; ++n) {
        const int col = n * 8 + 2 * t;
        if (col < C) {
            if (ra < M) {
                const float2 r = __half22float2(*reinterpret_cast<const __half2*>(res + ra * C + col));
                *reinterpret_cast<__half2*>(y + ra * C + col) = __floats2half2_rn(r.x + acc[n][0], r.y + acc[n][1]);
            }
            if (rb2 < M) {
                const float2 r = __half22float2(*reinterpret_cast<const __half2*>(res + rb2 * C + col));
                *reinterpret_cast<__half2*>(y + rb2 * C + col) = __floats2half2_rn(r.x + acc[n][2], r.y + acc[n][3]);
            }
        }
    }
}

#define SWIN_MLP(NAME, CP, N2, HC, WARPS, POST, ACC2, AREG)                                                          \
    extern "C" __global__ void __launch_bounds__(32 * WARPS) NAME(                                                    \
        const __half* x, __half* y, long long M, int C, int HP, const __half* w1, const float* b1, const __half* w2, \
        const float* b2, const float* gam, const float* bet, float eps, const __half* a1, const __half* a2,          \
        int lda2, float s2, const __half* gate, long long hw) {                                                      \
        mlp_tile<CP, N2, HC, WARPS, POST, ACC2, AREG>(x, y, M, C, HP, w1, b1, w2, b2, gam, bet, eps, a1, a2, lda2,   \
                                                      s2, gate, hw);                                                 \
    }

// widths: HAT-S 144, SwinIR-M / HAT / DRCT / Swin2SR 180, SwinIR-L 240, DRCT's dense growth 212 / 244 / 276 / 308
// (padded to 224 / 256 / 288 / 320). fc2 sums 4 chunks (k = 64) in fp16 per fp32 add. C 180, RTX 5060 Ti, 270400 rows:
// 1 / 2 / 4 / 8 chunks per add or fp32 mma 2.40 / 2.30 / 2.23 / 2.20 / 2.51 ms. Warps per block: the fastest that fit
// 99 KB of shared memory (C 144: 16 = exactly 99 KB; C 240: 7 > 6 > 4). AREG: the A rows stay in registers (C 192:
// 2.22 vs 2.35 ms) or are reloaded from shared memory per k step, which frees registers for more warps at C 144 (16
// warps 1.39 vs 12 warps with AREG 1.46 ms) and from C 224 up (C 240 3.61 vs 3.74 ms; C 224 2.99 vs 3.02). C 320: fp32 fc2 sums (ACC2 0), the fp16 ones spill (8.21 vs
// 8.81 ms). 270400 rows vs the unfused fp16-accumulate MLP (results/kopt_2026-12-09/swin_mlp_wide.md): C 212 2.99 vs
// 5.42, 244 4.43 vs 6.14, 276 6.63 vs 7.90, 308 8.21 vs 9.03 ms; 547-794 -> 109-159 MB.
SWIN_MLP(swin_mlp_pre_144, 144, 144, 16, 16, false, 4, false)
SWIN_MLP(swin_mlp_pre_192, 192, 192, 16, 8, false, 4, true)
SWIN_MLP(swin_mlp_pre_224, 224, 224, 16, 8, false, 4, false)
SWIN_MLP(swin_mlp_pre_240, 240, 240, 16, 7, false, 4, false)
SWIN_MLP(swin_mlp_pre_256, 256, 256, 16, 6, false, 4, false)
SWIN_MLP(swin_mlp_pre_288, 288, 288, 16, 5, false, 4, false)
SWIN_MLP(swin_mlp_pre_320, 320, 320, 16, 4, false, 0, false)
SWIN_MLP(swin_mlp_post_192, 192, 192, 16, 8, true, 4, true)
