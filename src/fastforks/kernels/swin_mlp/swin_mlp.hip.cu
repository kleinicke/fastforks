// `swin_mlp.cu` for AMD GPUs, on the matrix instructions of RDNA 3 (`../hip/wmma.h`): the same kernels, but a block is one wave
// that takes 16 rows from global memory to global memory. A lane has one row x: H^T = W1 X^T gives it 16 of its hidden values,
// which are the operand of Y^T += W2 H^T after the bias and the GELU. The rows wait in
// shared memory: with them in registers fewer waves fit on a SIMD (144 columns: 0.98 against 0.73 ms). From 276 columns on the separate modules are faster, so those kernels are missing.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "wmma.h"

DEVICE float r16(float v) { return (float)(_Float16)v; }
DEVICE float gelu(float v) {  // 0.5 v (1 + erf(v / sqrt 2)) within 1.1e-6, with erf(z) = 1 - 2^(-z P(z))
    const float z = fabsf(v) * 0.70710678f;
    const float p = fmaf(fmaf(fmaf(fmaf(0.00294416281f, z, -0.0295900628f), z, 0.148665652f), z, 0.918509364f), z, 1.62788904f);
    return 0.5f * v * (1.f + copysignf(1.f - __builtin_amdgcn_exp2f(-z * p), v));
}
typedef _Float16 Half4 __attribute__((vector_size(8)));
typedef GLOBAL Half4* Quad;  // rows are 8-byte aligned

// What the MLP is added to: 4 columns of a row (see swin_mlp.cu).
struct Residual {
    Global x, a1, a2, gate;
    int C, lda2;
    float s2;
    int64_t rows;  // of a gate
    DEVICE Half4 at(int64_t row, int col) const {
        Half4 v = *(Quad)(x + row * C + col);
        if (!a1) return v;
        const Half4 a = *(Quad)(a1 + row * C + col);
        Half4 b = {}, g = {};
        if (a2) b = *(Quad)(a2 + row * lda2 + col);
        if (a2 && gate) g = *(Quad)(gate + row / rows * C + col);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            float sum = r16((float)v[e] + (float)a[e]);
            if (a2) sum = fmaf(s2, gate ? r16((float)b[e] * (float)g[e]) : (float)b[e], sum);
            v[e] = (_Float16)sum;
        }
        return v;
    }
};

template <int CP, bool POST>
DEVICE void mlp(Residual const& in, __half* y, int64_t M, int HP, Global w1, const float* b1, Global w2, const float* b2, const float* gam,
                const float* bet, float eps) {
    constexpr int KT = CP / 16;
    const int lane = threadIdx.x & 15, C = in.C, high = upper() ? 8 : 0;
    const int64_t mine = (int64_t)blockIdx.x * 16 + lane, row = min(mine, M - 1);
    __shared__ __align__(16) __half smem[16 * CP];
    SHARED Aligned16* const stage = (SHARED Aligned16*)(SHARED char*)smem + lane * KT;
    {
        Half16 v[KT];
        float sum = 0.f, square = 0.f;
#pragma unroll
        for (int n = 0; n < KT; ++n)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                Half4 h = {};
                if (n * 16 + q * 4 < C) h = in.at(row, n * 16 + q * 4);
#pragma unroll
                for (int e = 0; e < 4; ++e) v[n][q * 4 + e] = h[e], sum += (float)h[e];
            }
        const float mean = sum / C;
        if (!POST)
#pragma unroll
            for (int n = 0; n < KT; ++n)
#pragma unroll
                for (int e = 0; e < 16; ++e)
                    if (n * 16 + e < C) square += ((float)v[n][e] - mean) * ((float)v[n][e] - mean);
        const float by = rsqrtf(square / C + eps);
#pragma unroll
        for (int n = 0; n < KT; ++n) {
            Half16 h = v[n];
            if (!POST)
#pragma unroll
                for (int e = 0; e < 16; ++e) {
                    const int c = n * 16 + e;
                    if (c < C) h[e] = (_Float16)(((float)h[e] - mean) * by * gam[c] + bet[c]);
                }
            if (!upper()) stage[n] = h;
        }
    }

    Float8 out[KT];
#pragma unroll
    for (int n = 0; n < KT; ++n) out[n] = Float8{};
    w1 += lane * CP, w2 += lane * 16;
    for (int j = 0; j < HP / 16; ++j) {
        __syncthreads();  // the loads of a step stay in it: the compiler would run out of registers
        Float8 hidden = {};
#pragma unroll
        for (int n = 0; n < KT; ++n) {
            const Half16 h = stage[n];
            hidden = multiply(load(w1 + (j * CP + n) * 16, false), h, hidden);
        }
        Half8 own;
#pragma unroll
        for (int e = 0; e < 8; ++e) own[e] = (_Float16)gelu(r16(hidden[e] + b1[j * 16 + 2 * e + (upper() ? 1 : 0)]));
        const Half16 h = all(own);
#pragma unroll
        for (int n = 0; n < KT; ++n) out[n] = multiply(load(w2 + ((int64_t)j * CP + n * 16) * 16, false), h, out[n]);
    }

    auto value = [&](int n, int e, float x) { return n * 16 + high + e < C ? r16(x + b2[n * 16 + high + e]) : 0.f; };
    float middle = 0.f, scale = 1.f;
    if constexpr (POST) {
        float sum = 0.f, square = 0.f;
#pragma unroll
        for (int n = 0; n < KT; ++n) {
            float o[8];
            eight(out[n], o);
#pragma unroll
            for (int e = 0; e < 8; ++e) sum += value(n, e, o[e]);
        }
        middle = (sum + opposite(sum)) / C;
#pragma unroll
        for (int n = 0; n < KT; ++n) {
            float o[8];
            eight(out[n], o);
#pragma unroll
            for (int e = 0; e < 8; ++e)
                if (n * 16 + high + e < C) square += (value(n, e, o[e]) - middle) * (value(n, e, o[e]) - middle);
        }
        scale = rsqrtf((square + opposite(square)) / C + eps);
    }
#pragma unroll
    for (int n = 0; n < KT; ++n) {
        float o[8];
        eight(out[n], o);
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int c = n * 16 + high + q * 4;
            if (c >= C || mine >= M) continue;
            Half4 h = in.at(row, c);  // again: the registers do not hold it as well
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float x = value(n, q * 4 + e, o[q * 4 + e]);
                if (POST) x = r16((x - middle) * scale * gam[c + e] + bet[c + e]);
                h[e] = (_Float16)((float)h[e] + x);
            }
            *(Half4*)(y + row * C + c) = h;
        }
    }
}

#define SWIN_MLP(NAME, CP, POST)                                                                                              \
    extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(32, 32))) void NAME(                                       \
        const __half* x, __half* y, long long M, int C, int HP, const __half* w1, const float* b1, const __half* w2,          \
        const float* b2, const float* gam, const float* bet, float eps, const __half* a1, const __half* a2, int lda2,         \
        float s2, const __half* gate, long long hw) {                                                                         \
        const Residual in{(Global)x, (Global)a1, (Global)a2, (Global)gate, C, lda2, s2, max(hw, 1ll)};                        \
        mlp<CP, POST>(in, y, M, HP, (Global)w1, b1, (Global)w2, b2, gam, bet, eps);                                           \
    }
SWIN_MLP(swin_mlp_pre_144, 144, false)
SWIN_MLP(swin_mlp_pre_192, 192, false)
SWIN_MLP(swin_mlp_pre_224, 224, false)
SWIN_MLP(swin_mlp_pre_240, 240, false)
SWIN_MLP(swin_mlp_pre_256, 256, false)
SWIN_MLP(swin_mlp_post_192, 192, true)
