// swin_attn: Swin v1 window attention for 12 x 12 windows and head dim 32, fp16 in / out, fp32 accumulation.
// O = softmax(scale * Q K^T + bias + shift mask) V per (window, head). The relative position bias is read from its cached
// [nH, N, N] table and the shifted-window mask is computed from the window's grid position, so neither the bias + mask sum
// (B * nW * nH * N * N) nor a mask tensor is materialised. The window's Q, K and V (144 x 32 each) fit in shared memory.
#include <cuda_fp16.h>
#include <stdint.h>
#include "tensor_core.h"

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ float fast_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

constexpr int WS = 12, N = WS * WS, D = 32, THREADS = 288;  // 9 warps x 16 query rows
constexpr float LOG2E = 1.4426950408889634f;
#define NEG_INF __int_as_float(0xff800000)

// swizzled [rows][32] fp16 tile: 4 chunks of 16 B per row, chunk XOR ((row >> 1) & 3) -> conflict-free ldmatrix
__device__ __forceinline__ int swz(int row, int chunk) { return row * D + ((chunk ^ ((row >> 1) & 3)) << 3); }

// q, k, v: element (window w = b * nW + i, token t, head h, d) at ptr[w * sw + t * st + h * sh + d] (e.g. views into the
// packed [B, nW * N, 3, nH, 32] qkv output); o: contiguous [B * nW, N, nH, 32]; bias: contiguous fp16 [nH, N, N].
// Grid (nH, B * nW). The keys run in chunks of KC 8-key tiles with an online softmax (base 2; KC = 18: one chunk).
// shift > 0: tokens of the last window row / column carry upstream's region labels (3 * ry + rx); keys of another
// label than the query are masked out (every query keeps itself, so no row is empty).
// MAP: q, k, v and o are in image order instead, [B, H, W] rows of st and nH * 32 values (sw: H * W * st), the windows those of
// the map zero-padded to multiples of 12 and rolled by (-shift, -shift). A padding token's q, k and v are the bias `pad` of
// the qkv projection [3, nH, 32], and its output is dropped.
template <int KC, bool MAP>
__device__ __forceinline__ void swin_attn_impl(const __half* __restrict__ q, const __half* __restrict__ k,
                                               const __half* __restrict__ v, __half* __restrict__ o,
                                               const __half* __restrict__ bias, long long sw, int st, int sh, int nW,
                                               int nWw, int shift, float scale_log2, const __half* pad,
                                               int H, int W) {
    __shared__ __align__(128) __half sQ[N * D];
    __shared__ __align__(128) __half sK[N * D];
    __shared__ __align__(128) __half sV[N * D];
    const int h = blockIdx.x, bw = blockIdx.y, nH = gridDim.x;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int w = bw % nW;
    // the image token of window token t, -1 for padding
    auto token = [&](int t) {
        int y = w / nWw * WS + t / WS + shift, x = w % nWw * WS + t % WS + shift;
        if (y >= nW / nWw * WS) y -= nW / nWw * WS;
        if (x >= nWw * WS) x -= nWw * WS;
        return y < H && x < W ? y * W + x : -1;
    };
    const long long base = (long long)(MAP ? bw / nW : bw) * sw + (long long)h * sh;
#pragma unroll
    for (int i = 0; i < 2; ++i) {  // 144 rows x 4 chunks = 576 per matrix
        const int c = tid + i * THREADS, row = c >> 2, ch = c & 3;
        const int s = swz(row, ch), at = MAP ? token(row) : row;
        const long long off = base + (long long)at * st + ch * 8;
        const __half* src = MAP && at < 0 ? pad + h * sh + ch * 8 : q + off;
        cp16(smem_u32(sQ + s), src);
        cp16(smem_u32(sK + s), src + (k - q));
        cp16(smem_u32(sV + s), src + (v - q));
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    const int r0 = warp * 16;
    uint32_t qa[2][4];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk)
        ldsm_x4(smem_u32(sQ + swz(r0 + (lane & 15), kk * 2 + (lane >> 4))), qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3]);

    const bool lr = shift > 0 && w / nWw == nW / nWw - 1, lc = shift > 0 && w % nWw == nWw - 1;
    const bool masked = lr || lc;
    const int tr = (WS - shift) * WS, tc = WS - shift;
    auto label = [&](int t) { return 3 * (lr && t >= tr) + (lc && t % WS >= tc); };
    const int g = lane >> 2, qd = lane & 3, ra = r0 + g, rb = ra + 8;
    const int la = label(ra), lb = label(rb);
    const __half* bias_a = bias + ((long long)h * N + ra) * N + qd * 2;
    const __half* bias_b = bias_a + 8 * N;

    float m_a = NEG_INF, m_b = NEG_INF, l_a = 0.f, l_b = 0.f;
    float acc[4][4];
#pragma unroll
    for (int u = 0; u < 4; ++u) acc[u][0] = acc[u][1] = acc[u][2] = acc[u][3] = 0.f;

#pragma unroll
    for (int c0 = 0; c0 < N / 8; c0 += KC) {
        float s[KC][4];
#pragma unroll
        for (int t = 0; t < KC; ++t) s[t][0] = s[t][1] = s[t][2] = s[t][3] = 0.f;
#pragma unroll
        for (int t = 0; t < KC; t += 2) {
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                uint32_t b0, b1, b2, b3;
                ldsm_x4(smem_u32(sK + swz((c0 + t + (lane >> 4)) * 8 + (lane & 7), kk * 2 + ((lane >> 3) & 1))), b0, b1,
                        b2, b3);
                mma16816(s[t], qa[kk], b0, b1);
                mma16816(s[t + 1], qa[kk], b2, b3);
            }
        }
        float mx_a = NEG_INF, mx_b = NEG_INF;
#pragma unroll
        for (int t = 0; t < KC; ++t) {  // x * log2 e with x = scale * q.k + bias
            const int col = (c0 + t) * 8;
            const float2 ba = __half22float2(__ldg(reinterpret_cast<const __half2*>(bias_a + col)));
            const float2 bb = __half22float2(__ldg(reinterpret_cast<const __half2*>(bias_b + col)));
            s[t][0] = fmaf(s[t][0], scale_log2, ba.x * LOG2E);
            s[t][1] = fmaf(s[t][1], scale_log2, ba.y * LOG2E);
            s[t][2] = fmaf(s[t][2], scale_log2, bb.x * LOG2E);
            s[t][3] = fmaf(s[t][3], scale_log2, bb.y * LOG2E);
            if (masked) {
                const int l0 = label(col + qd * 2), l1 = label(col + qd * 2 + 1);
                if (l0 != la) s[t][0] = NEG_INF;
                if (l1 != la) s[t][1] = NEG_INF;
                if (l0 != lb) s[t][2] = NEG_INF;
                if (l1 != lb) s[t][3] = NEG_INF;
            }
            mx_a = fmaxf(mx_a, fmaxf(s[t][0], s[t][1]));
            mx_b = fmaxf(mx_b, fmaxf(s[t][2], s[t][3]));
        }
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 1));
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 2));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 1));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 2));
        const float n_a = fmaxf(m_a, mx_a), n_b = fmaxf(m_b, mx_b);
        const float u_a = n_a == NEG_INF ? 0.f : n_a, u_b = n_b == NEG_INF ? 0.f : n_b;  // all masked so far
        if (c0 > 0) {
            const float al_a = fast_exp2(m_a - u_a), al_b = fast_exp2(m_b - u_b);
            l_a *= al_a;
            l_b *= al_b;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                acc[u][0] *= al_a;
                acc[u][1] *= al_a;
                acc[u][2] *= al_b;
                acc[u][3] *= al_b;
            }
        }
        m_a = n_a;
        m_b = n_b;
        uint32_t pf[KC / 2][4];
#pragma unroll
        for (int t = 0; t < KC; ++t) {
            const float p0 = fast_exp2(s[t][0] - u_a), p1 = fast_exp2(s[t][1] - u_a);
            const float p2 = fast_exp2(s[t][2] - u_b), p3 = fast_exp2(s[t][3] - u_b);
            l_a += p0 + p1;
            l_b += p2 + p3;
            pf[t >> 1][(t & 1) * 2 + 0] = pack_h2(p0, p1);
            pf[t >> 1][(t & 1) * 2 + 1] = pack_h2(p2, p3);
        }
#pragma unroll
        for (int j = 0; j < KC / 2; ++j) {
            const int kc = c0 / 2 + j;
#pragma unroll
            for (int u = 0; u < 4; u += 2) {
                uint32_t b0, b1, b2, b3;
                ldsm_x4_t(smem_u32(sV + swz(kc * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, u + (lane >> 4))), b0, b1, b2,
                          b3);
                mma16816(acc[u], pf[j], b0, b1);
                mma16816(acc[u + 1], pf[j], b2, b3);
            }
        }
    }
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 1);
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 2);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 1);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 2);
    const float ia = 1.f / l_a, ib = 1.f / l_b;
    // stage the warp's 16 output rows in its own rows of sQ (its Q fragments are in registers), then 16-byte stores
    __syncwarp();
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        *reinterpret_cast<uint32_t*>(sQ + swz(ra, u) + qd * 2) = pack_h2(acc[u][0] * ia, acc[u][1] * ia);
        *reinterpret_cast<uint32_t*>(sQ + swz(rb, u) + qd * 2) = pack_h2(acc[u][2] * ib, acc[u][3] * ib);
    }
    __syncwarp();
    __half* ob = o + (long long)(MAP ? bw / nW * H * W : bw * N) * nH * D + h * D;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = lane + i * 32, row = r0 + (idx >> 2), ch = idx & 3;
        const int at = MAP ? token(row) : row;
        if (MAP && at < 0) continue;
        *reinterpret_cast<uint4*>(ob + (long long)at * nH * D + ch * 8) = *reinterpret_cast<const uint4*>(sQ + swz(row, ch));
    }
}

#define SWIN_ATTN(NAME, KC, MINB)                                                                                         \
    extern "C" __global__ void __launch_bounds__(THREADS, MINB)                                                           \
        NAME(const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,                    \
             __half* __restrict__ o, const __half* __restrict__ bias, long long sw, int st, int sh, int nW, int nWw,      \
             int shift, float scale_log2) {                                                                               \
        swin_attn_impl<KC, false>(q, k, v, o, bias, sw, st, sh, nW, nWw, shift, scale_log2, nullptr, 0, 0);               \
    }

// KC = 6 (three 48-key chunks): 72 registers, 3 CTAs / SM. One chunk (KC = 18, 96 registers) was 5-10 % slower (mb0.log).
SWIN_ATTN(swin_attn_w12_k6, 6, 3)

// qkv [B, H, W, 3, nH, 32], o [B, H, W, nH, 32], pad [3, nH, 32]; grid (nH, B * nW)
extern "C" __global__ __launch_bounds__(THREADS, 3) void swin_attn_map_w12_k6(
    const __half* __restrict__ qkv, __half* __restrict__ o, const __half* __restrict__ bias, const __half* __restrict__ pad,
    int H, int W, int shift, float scale_log2) {
    const int C = gridDim.x * D, nWw = (W + WS - 1) / WS;
    swin_attn_impl<6, true>(qkv, qkv + C, qkv + 2 * C, o, bias, (long long)H * W * 3 * C, 3 * C, D,
                            (H + WS - 1) / WS * nWw, nWw, shift, scale_log2, pad, H, W);
}
