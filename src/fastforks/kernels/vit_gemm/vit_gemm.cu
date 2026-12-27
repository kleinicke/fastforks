// Fused fp16 GEMMs for ViT blocks with RoPE and SwiGLU (DINOv3): the dpt_fused GEMM with two more epilogues.
//
// The GEMM of `fused_conv.h`, compiled once: the problem size is a runtime argument, the caller picks a tile
// (`_gemm.tile`). Each thread finishes 8 consecutive output columns n .. n + 7 of a row p from registers:
//
//   v = (acc + bias[n]) * scale[n] + res[p, n]                     (every term optional), then by mode:
//   0 plain   y[p, n] = v
//   1 swiglu  the weight rows come in groups of 4 gate rows then the same 4 up rows (columns n .. n + 3 = gate,
//             n + 4 .. n + 7 = up of outputs n / 2 .. n / 2 + 3):  y[p, n / 2 + k] = silu(g_k) * u_k
//   3 geglu   as swiglu with the exact GELU: y[p, n / 2 + k] = gelu(g_k) * u_k
//   4 gelu    y[p, n] = gelu(v)
//   5 glu     as swiglu without an activation: y[p, n / 2 + k] = g_k * u_k
//   2 rope    columns [0, 2 cw) are q | k heads of 64 dims with each head's rows permuted so that the 8 columns at
//             8 j hold dims 4 j .. 4 j + 3 and 32 + 4 j .. 32 + 4 j + 3; the rest (v) is plain. Token t = p % ntok
//             (np = t - npre): np >= 0 rotates the pair (x1, x2) of dims (d, 32 + d) by cs[np] (fp32 [ntok - npre, 2,
//             32]: cos | sin), q also times qs; prefix tokens (np < 0) only scale q. Written back to the plain dims
//             (the fastbb rope_qk_h kernel).
//
// y may alias res (in-place residual): each thread loads the residual vectors of a step before writing them.
// x [M, K] (row stride lda), w [N, K] row-major. Requirements (checked, status 1 otherwise): K, lda, row strides % 8 == 0,
// 16-byte aligned pointers. Status: 0 ran, 1 geometry not supported, 2 / 3 CUDA error, -1 unknown configuration.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

struct EpiArgs {
    const __half* bias;  // [N] or null
    const float* scale;  // [N] or null (applied to acc + bias, before the residual)
    const __half* res;   // [M, lres] or null
    int lres;
    __half* y;
    int ldy;
    int mode;           // 0 plain, 1 swiglu, 2 rope, 3 geglu, 4 gelu, 5 glu
    const float* cs;    // rope: fp32 [ntok - npre, 2, 32]
    int ntok, npre, cw;  // rope: tokens per sequence, prefix tokens, q (= k) width
    float qs;           // rope: q scale
};

#include "fused_conv.h"

static bool al16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; }

static bool epi_ok(EpiArgs const& e, int N) {
    if (!e.y || !al16(e.y) || !al16(e.bias) || !al16(e.scale) || !al16(e.res)) return false;
    if (N % 8 || e.ldy % 8 || (e.res && e.lres % 8)) return false;
    switch (e.mode) {
        case 0: return e.ldy >= N;
        case 4: return !e.res && e.ldy >= N;
        case 1:
        case 3:
        case 5: return !e.res && e.ldy >= N / 2 && (e.ldy % 4) == 0;
        case 2: return e.cs && al16(e.cs) && e.cw > 0 && e.cw % 64 == 0 && N >= 2 * e.cw && e.ntok > 0 && e.npre >= 0 &&
                       e.npre <= e.ntok && e.ldy >= N;
    }
    return false;
}

DEVICE uint2 pack4(float a, float b, float c, float d) {
    __align__(8) const __half h[4] = {__float2half(a), __float2half(b), __float2half(c), __float2half(d)};
    return *reinterpret_cast<const uint2*>(h);
}

DEVICE void store(EpiArgs const& a, long long p, int n, int N, float (&v)[8]) {
    if (a.res) add(v, at8(a.res + p * a.lres + n));
    __half* y = a.y + p * a.ldy;
    if (a.mode & 1) {  // v[0..3] gate, v[4..7] up
        float g[4] = {v[0], v[1], v[2], v[3]};
        activate(g, a.mode == 1 ? 3 : a.mode == 3 ? 5 : 0);
        *reinterpret_cast<uint2*>(y + n / 2) = pack4(g[0] * v[4], g[1] * v[5], g[2] * v[6], g[3] * v[7]);
        return;
    }
    if (a.mode == 2 && n < 2 * a.cw) {  // RoPE on q / k: v[0..3] dims d.., v[4..7] dims 32 + d..
        const int key = n >= a.cw, w = n - key * a.cw, d = (w & 63) >> 1, np = int(p) % a.ntok - a.npre;
        const float m = key ? 1.f : a.qs;
        float4 c = {m, m, m, m}, s = {};
        if (np >= 0) {
            const float* cs = a.cs + (long long)np * 64 + d;
            c = __ldg(reinterpret_cast<const float4*>(cs)), s = __ldg(reinterpret_cast<const float4*>(cs + 32));
            c = {c.x * m, c.y * m, c.z * m, c.w * m}, s = {s.x * m, s.y * m, s.z * m, s.w * m};
        }
        y += key * a.cw + (w & ~63) + d;
        *reinterpret_cast<uint2*>(y) = pack4(v[0] * c.x - v[4] * s.x, v[1] * c.y - v[5] * s.y, v[2] * c.z - v[6] * s.z, v[3] * c.w - v[7] * s.w);
        *reinterpret_cast<uint2*>(y + 32) = pack4(v[4] * c.x + v[0] * s.x, v[5] * c.y + v[1] * s.y, v[6] * c.z + v[2] * s.z, v[7] * c.w + v[3] * s.w);
        return;
    }
    if (a.mode == 4) activate(v, 5);
    put8(y + n, pack(v));
}

// ---------------------------------------------------------------- GEMM y[M, N] = epilogue(x[M, K] @ w[N, K]^T)
extern "C" int vit_gemm(int cfg, int M, int N, int K, const void* x, int lda, const void* w, const EpiArgs* e,
                        void* stream) {
    if (M <= 0 || K % 8 || lda % 8 || lda < K || !al16(x) || !al16(w) || !epi_ok(*e, N)) return 1;
    return run_gemm(cfg, M, N, K, x, lda, w, e->bias, e->scale, *e, (cudaStream_t)stream);
}
