// Classification kernels (fast-vision-models `mbconv.cu`, exp 008): depthwise conv with channel multiplier (dwmult),
// channel gather, EfficientViT ReLU linear attention on tensor cores (linattn2) and the direct stem conv (stem_direct).
// The Python wrappers (`_optimize/ops.py`) check the arguments and allocate the outputs.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "tensor_core.h"

namespace {

__device__ __forceinline__ float actf(float v, int act) {
    switch (act) {
        case 1: return v < 0.f ? 0.f : v;  // NaN stays NaN
        case 2: return v < 0.f ? 0.f : v > 6.f ? 6.f : v;
        case 3: return __fdividef(v, 1.f + __expf(-v));
        case 4: return v * fminf(fmaxf(v + 3.f, 0.f), 6.f) * (1.f / 6.f);
        case 5: return 0.5f * v * (1.f + erff(v * 0.70710678118654752f));
        case 6: return 0.5f * v * (1.f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    }
    return v;
}

__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void ldsm2(unsigned& r0, unsigned& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(smem_u32(p)));
}
__device__ __forceinline__ unsigned h2u(__half2 h) { return *reinterpret_cast<unsigned*>(&h); }
}  // namespace

// depthwise conv with channel multiplier (groups == C, K = C * mult; FastViT patch embeddings), NHWC fp16, w [R, S, K]
__global__ void dwmult_kernel(const __half* __restrict__ x, const __half* __restrict__ w, const __half* __restrict__ b,
                              __half* __restrict__ y, int N, int H, int W, int C, int K8, int mult, int P, int Q, int R, int S,
                              int sh, int sw, int ph, int pw, int act) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    long long total = (long long)N * P * Q * K8;
    if (i >= total) return;
    int c = i % K8; long long t = i / K8; int q = t % Q; t /= Q; int p = t % P; int n = t / P;
    float acc[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = b ? __half2float(b[c * 8 + k]) : 0.f;
    for (int r = 0; r < R; ++r) {
        int h = p * sh - ph + r; if (h < 0 || h >= H) continue;
        for (int s2 = 0; s2 < S; ++s2) {
            int ww = q * sw - pw + s2; if (ww < 0 || ww >= W) continue;
            const __half* xp = x + (((long long)n * H + h) * W + ww) * C;
            uint4 g = __ldg(reinterpret_cast<const uint4*>(w + ((long long)r * S + s2) * K8 * 8) + c);
            const __half* hg = reinterpret_cast<const __half*>(&g);
            if (mult == 2) {     // 8 outputs <- 4 consecutive inputs (8-byte load)
                uint2 u = __ldg(reinterpret_cast<const uint2*>(xp + c * 4));
                const __half* hx = reinterpret_cast<const __half*>(&u);
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[k] += __half2float(hx[k >> 1]) * __half2float(hg[k]);
            } else {
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[k] += __half2float(__ldg(xp + (c * 8 + k) / mult)) * __half2float(hg[k]);
            }
        }
    }
    __align__(16) __half o[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = __float2half(actf(acc[k], act));
    reinterpret_cast<uint4*>(y)[i] = *reinterpret_cast<uint4*>(o);
}

// x [N, H, W, C] fp16; w [R, S, K] (K = C * mult, K % 8 == 0); y [N, P, Q, K]
extern "C" int fvm_dwmult(const void* x, const void* w, const void* bias, void* y, int N, int H, int W, int C, int K, int R,
                          int S, int sh, int sw, int ph, int pw, int act, cudaStream_t st) {
    int P = (H + 2 * ph - R) / sh + 1, Q = (W + 2 * pw - S) / sw + 1;
    long long total = (long long)N * P * Q * (K / 8);
    dwmult_kernel<<<(total + 127) / 128, 128, 0, st>>>((const __half*)x, (const __half*)w, (const __half*)bias, (__half*)y, N,
                                                       H, W, C, K / 8, K / C, P, Q, R, S, sh, sw, ph, pw, act);
    return (int)cudaGetLastError();
}

// out[p, gdst[b] + k] = x[p, gsrc[8 b + k]] (-1: 0) for every pixel (ShuffleNet passthrough channels), x / out channels-last
__global__ void chan_gather_kernel(const __half* __restrict__ x, __half* __restrict__ y, const int* __restrict__ gsrc,
                                   const int* __restrict__ gdst, long long npix, int nb, int ldx, int ldy) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= npix * nb) return;
    int b = i % nb; long long p = i / nb;
    const __half* xr = x + p * ldx;
    __align__(16) __half o[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) { int sc = __ldg(gsrc + b * 8 + k); o[k] = sc >= 0 ? xr[sc] : __float2half(0.f); }
    *reinterpret_cast<uint4*>(y + p * ldy + __ldg(gdst + b)) = *reinterpret_cast<const uint4*>(o);
}

// out[p, gdst[b] + k] = x[p, gsrc[8 b + k]] for npix pixels; ldx / ldy = channel counts of x / out
extern "C" int fvm_chan_gather(const void* x, void* y, const int* gsrc, const int* gdst, long long npix, int nb, int ldx,
                               int ldy, cudaStream_t st) {
    chan_gather_kernel<<<(npix * nb + 255) / 256, 256, 0, st>>>((const __half*)x, (__half*)y, gsrc, gdst, npix, nb, ldx, ldy);
    return (int)cudaGetLastError();
}

__device__ __forceinline__ void ldsm4t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}

// ReLU linear attention (EfficientViT LiteMLA, head dim 32) on tensor cores, fp32 accumulation. Heads 0..HA-1 come from
// xa [B, H, W, HA*96], heads HA.. from xb [B, H, W, HB*96] (per head [q | k | v]: the qkv conv output and the multi-scale
// aggregate, no concatenation). One CTA (4 warps) per (head, image):
//   phase A: KV[32][40] = sum_p relu(k_p)^T [v_p, 1, 0..] / HW   (mma, A = K^T via ldmatrix.trans, warps split the pixels)
//   phase B: out_p = relu(q_p) KV[:, :32] / (relu(q_p) KV[:, 32] + eps / HW)  -> y[b, p, h*32 + d]
__global__ void __launch_bounds__(128) linattn_tc(const __half* __restrict__ xa, const __half* __restrict__ xb,
                                                  __half* __restrict__ y, int HW, int HA, int HB, float eps) {
    constexpr int SK = 40, SV = 48;
    __shared__ __align__(16) __half Ks[64 * SK];
    __shared__ __align__(16) __half Vs[64 * SV];
    __shared__ __align__(16) float red[4][32 * 40];
    __shared__ __align__(16) __half KVt[40 * SK];
    const int h = blockIdx.x, b = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ld = h < HA ? HA * 96 : HB * 96;
    const __half* xh = (h < HA ? xa + (long long)b * HW * ld + h * 96 : xb + (long long)b * HW * ld + (h - HA) * 96);
    const int g = lane >> 2, t4 = lane & 3;
    float acc[2][5][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 5; ++j)
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[i][j][k] = 0.f;
    for (int p0 = 0; p0 < HW; p0 += 64) {
        for (int i = tid; i < 64 * 8; i += 128) {
            int p = i / 8, part = i % 8;
            uint4 u = make_uint4(0, 0, 0, 0);
            if (p0 + p < HW) u = __ldg(reinterpret_cast<const uint4*>(xh + (long long)(p0 + p) * ld + 32) + part);
            __half2* hv = reinterpret_cast<__half2*>(&u);
            if (part < 4) {
#pragma unroll
                for (int k = 0; k < 4; ++k) hv[k] = __hmax2(hv[k], __float2half2_rn(0.f));
                *reinterpret_cast<uint4*>(Ks + p * SK + part * 8) = u;
            } else {
                *reinterpret_cast<uint4*>(Vs + p * SV + (part - 4) * 8) = u;
            }
            if (part == 0) {   // ones column (32) for valid pixels, zeros 33..39
                __align__(16) __half o[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) o[k] = __float2half(k == 0 && p0 + p < HW ? 1.f : 0.f);
                *reinterpret_cast<uint4*>(Vs + p * SV + 32) = *reinterpret_cast<const uint4*>(o);
            }
        }
        __syncthreads();
        {
            const int kp = warp * 16;     // this warp's k16 slice of the 64 pixels
            unsigned af[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int p = kp + (lane & 7) + ((lane >> 4) & 1) * 8, i = mi * 16 + ((lane >> 3) & 1) * 8;
                ldsm4t(af[mi][0], af[mi][1], af[mi][2], af[mi][3], Ks + p * SK + i);
            }
#pragma unroll
            for (int nj = 0; nj < 5; nj += 2) {
                int p = kp + (lane & 7) + ((lane >> 3) & 1) * 8, d = nj * 8 + ((lane >> 4) & 1) * 8;
                unsigned b0, b1, b2, b3;
                ldsm4t(b0, b1, b2, b3, Vs + p * SV + d);     // nj = 4: second pair reads cols 40..47 (unused)
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma16816(acc[mi][nj], af[mi], b0, b1);
                    if (nj + 1 < 5) mma16816(acc[mi][nj + 1], af[mi], b2, b3);
                }
            }
        }
        __syncthreads();
    }
    // reduce the 4 warps' partial KV, scale by 1 / HW, store transposed fp16 KVt[d][i]
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < 5; ++nj)
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int i = mi * 16 + g + (k >> 1) * 8, d = nj * 8 + t4 * 2 + (k & 1);
                red[warp][i * 40 + d] = acc[mi][nj][k];
            }
    __syncthreads();
    const float inv = 1.f / HW;
    for (int e = tid; e < 32 * 40; e += 128) {
        int i = e / 40, d = e % 40;
        float v = (red[0][e] + red[1][e] + red[2][e] + red[3][e]) * inv;
        KVt[d * SK + i] = __float2half(v);
    }
    __syncthreads();
    // phase B
    unsigned bf[5][2][2];   // B fragments of KV (k = i 0..31, n = d), constant over pixels
#pragma unroll
    for (int nj = 0; nj < 5; ++nj)
#pragma unroll
        for (int kk = 0; kk < 2; ++kk)
            ldsm2(bf[nj][kk][0], bf[nj][kk][1], KVt + (nj * 8 + (lane & 7)) * SK + kk * 16 + ((lane >> 3) & 1) * 8);
    const float epsn = eps * inv;
    for (int p0 = warp * 16; p0 < HW; p0 += 64) {
        // A = relu(q) rows p0..p0+15 straight from global into fragments (row g / g+8, cols 2t.. per k16 half)
        unsigned af[2][4];
#pragma unroll
        for (int kk = 0; kk < 2; ++kk)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                int p = p0 + g + (r & 1) * 8, i = kk * 16 + t4 * 2 + (r >> 1) * 8;
                __half2 v = p < HW ? *reinterpret_cast<const __half2*>(xh + (long long)p * ld + i) : __float2half2_rn(0.f);
                v = __hmax2(v, __float2half2_rn(0.f));
                af[kk][r] = h2u(v);
            }
        float o[5][4];
#pragma unroll
        for (int nj = 0; nj < 5; ++nj) {
#pragma unroll
            for (int k = 0; k < 4; ++k) o[nj][k] = 0.f;
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) mma16816(o[nj], af[kk], bf[nj][kk][0], bf[nj][kk][1]);
        }
        float den0 = __shfl_sync(0xffffffffu, o[4][0], lane & ~3), den1 = __shfl_sync(0xffffffffu, o[4][2], lane & ~3);
        float i0 = 1.f / (den0 + epsn), i1 = 1.f / (den1 + epsn);
        int pa = p0 + g, pb = p0 + g + 8;
        __half* ya = y + ((long long)b * HW + pa) * (HA + HB) * 32 + h * 32;
        __half* yb = y + ((long long)b * HW + pb) * (HA + HB) * 32 + h * 32;
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            int d = nj * 8 + t4 * 2;
            if (pa < HW) *reinterpret_cast<__half2*>(ya + d) = __floats2half2_rn(o[nj][0] * i0, o[nj][1] * i0);
            if (pb < HW) *reinterpret_cast<__half2*>(yb + d) = __floats2half2_rn(o[nj][2] * i1, o[nj][3] * i1);
        }
    }
}

// xa [B, H, W, HA * 96], xb [B, H, W, HB * 96] fp16; y [B, H, W, (HA + HB) * 32]
extern "C" int fvm_linattn2(const void* xa, const void* xb, void* y, int B, int HW, int HA, int HB, float eps, cudaStream_t st) {
    linattn_tc<<<dim3(HA + HB, B), 128, 0, st>>>((const __half*)xa, (const __half*)xb, (__half*)y, HW, HA, HB, eps);
    return (int)cudaGetLastError();
}

// direct stem conv straight from the network input: x fp32 (or fp16) NCHW [N, C <= 4, H, W] -> y fp16 NHWC [N, K, P, Q]
// (replaces the fp32 -> NHWC8 conversion kernel + the implicit-GEMM stem). One thread = one output pixel x all K channels,
// half2 accumulation (as the tensor-core convs), weights [R*S*C][K] in smem (8-channel vector loads, broadcast).
template <int K, class T>
__global__ void __launch_bounds__(128) stem_direct_kernel(const T* __restrict__ x, const __half* __restrict__ w,
                                                          const __half* __restrict__ b, __half* __restrict__ y, int N, int C,
                                                          int H, int W, int P, int Q, int R, int S, int sh, int sw, int ph,
                                                          int pw, int act) {
    extern __shared__ __align__(16) __half ws[];
    const int nw = R * S * C * K;
    for (int i = threadIdx.x * 8; i < nw; i += blockDim.x * 8)
        *reinterpret_cast<uint4*>(ws + i) = __ldg(reinterpret_cast<const uint4*>(w + i));
    __syncthreads();
    long long pix = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (pix >= (long long)N * P * Q) return;
    int q = pix % Q; long long t = pix / Q; int p = t % P; int n = t / P;
    __half2 acc[K / 2];
#pragma unroll
    for (int k = 0; k < K / 2; ++k) acc[k] = __float2half2_rn(0.f);
    const long long HW = (long long)H * W;
    const T* xn = x + (long long)n * C * HW;
    for (int r = 0; r < R; ++r) {
        int ih = p * sh - ph + r;
        if (ih < 0 || ih >= H) continue;
        for (int s2 = 0; s2 < S; ++s2) {
            int iw = q * sw - pw + s2;
            if (iw < 0 || iw >= W) continue;
            const __half* wt = ws + ((r * S + s2) * C) * K;
            for (int c = 0; c < C; ++c) {
                __half2 xv = __float2half2_rn((float)xn[c * HW + (long long)ih * W + iw]);
#pragma unroll
                for (int k8 = 0; k8 < K / 8; ++k8) {
                    uint4 wv = *reinterpret_cast<const uint4*>(wt + c * K + k8 * 8);
                    const __half2* hw = reinterpret_cast<const __half2*>(&wv);
#pragma unroll
                    for (int j = 0; j < 4; ++j) acc[k8 * 4 + j] = __hfma2(xv, hw[j], acc[k8 * 4 + j]);
                }
            }
        }
    }
    __half* yo = y + pix * K;
#pragma unroll
    for (int k8 = 0; k8 < K / 8; ++k8) {
        __align__(16) __half o[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 v = __half22float2(acc[k8 * 4 + j]);
            float b0 = b ? __half2float(b[k8 * 8 + 2 * j]) : 0.f, b1 = b ? __half2float(b[k8 * 8 + 2 * j + 1]) : 0.f;
            o[2 * j] = __float2half(actf(v.x + b0, act));
            o[2 * j + 1] = __float2half(actf(v.y + b1, act));
        }
        *reinterpret_cast<uint4*>(yo + k8 * 8) = *reinterpret_cast<const uint4*>(o);
    }
}

// x [N, C <= 4, H, W] contiguous fp32 (f32 = 1) or fp16; w_t [R, S, C, K] fp16; y [N, P, Q, K] fp16.
// Returns 1 if K is not one of 16, 24, 32, 40, 48, 64.
extern "C" int fvm_stem_direct(const void* x, int f32, const void* w_t, const void* bias, void* y, int N, int C, int H, int W,
                               int K, int R, int S, int sh, int sw, int ph, int pw, int act, cudaStream_t st) {
    int P = (H + 2 * ph - R) / sh + 1, Q = (W + 2 * pw - S) / sw + 1;
    long long total = (long long)N * P * Q;
    int smem = R * S * C * K * 2;
    dim3 grid((total + 127) / 128);
    const __half* wp = (const __half*)w_t; const __half* bp = (const __half*)bias;
    __half* yp = (__half*)y;
#define STEM_K(KK)                                                                                                         \
    if (K == KK) {                                                                                                         \
        if (f32)                                                                                                           \
            stem_direct_kernel<KK, float><<<grid, 128, smem, st>>>((const float*)x, wp, bp, yp, N, C, H, W, P, Q, R, S, sh, \
                                                                   sw, ph, pw, act);                                       \
        else                                                                                                               \
            stem_direct_kernel<KK, __half><<<grid, 128, smem, st>>>((const __half*)x, wp, bp, yp, N, C, H, W, P, Q, R, S,  \
                                                                    sh, sw, ph, pw, act);                                  \
        return (int)cudaGetLastError();                                                                                    \
    }
    STEM_K(16) STEM_K(24) STEM_K(32) STEM_K(40) STEM_K(48) STEM_K(64)
#undef STEM_K
    return 1;
}
