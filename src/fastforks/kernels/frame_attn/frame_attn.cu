// frame_attn: the pieces of a temporal (across-frames) transformer on frame-major fp16 token rows, so a motion module
// (AnimateDiff / Video Depth Anything) runs on its NHWC feature maps with no layout copies. Row r = (b * F + f) * P + p:
// batch b, frame f < F, position p < P (an image's pixels).
//   fa_attn_hd{D}: per position, softmax(scale q k^T) v over the F <= 32 frames, heads of dim D. Lane = query frame,
//                  warp = head; the position's K / V rows sit in shared memory and are read as broadcasts; scores,
//                  softmax and the P V sum in fp32 (exp2), output fp16.
//   fa_ln:         LayerNorm of fp16 rows (C % 64 == 0, C <= 1024), fp32 two-pass stats, optionally + pe[f] (fp16
//                  [F, C], added to the rounded LN output as PyTorch's fp16 add does).
//   fa_geglu:      out = a * gelu(g) of the GEGLU projection [M, 2N] = [a | g] (gelu rounded to fp16 first, as
//                  `F.gelu(g).mul_(a)` in fp16).
//   fa_gn_part / fa_gn_final / fa_gn_apply: GroupNorm of [N, P, C] (NHWC) with fp32 two-pass stats, deterministic
//                  (fixed-order partial sums, no atomics); apply y = x * a[n, c] + b[n, c] as PyTorch's fused form.
#include <cuda_fp16.h>
#include <stdint.h>

#define NEG_INF __int_as_float(0xff800000)

__device__ __forceinline__ void h8_to_f(const uint4 u, float* f) {
    const __half2* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float2 t = __half22float2(h[e]);
        f[2 * e] = t.x;
        f[2 * e + 1] = t.y;
    }
}
__device__ __forceinline__ uint4 f_to_h8(const float* f) {
    uint4 u;
    __half2* h = reinterpret_cast<__half2*>(&u);
#pragma unroll
    for (int e = 0; e < 4; ++e) h[e] = __floats2half2_rn(f[2 * e], f[2 * e + 1]);
    return u;
}

// grid (P, B, ceil(H / 8)), block 32 * min(H - 8 * blockIdx.z, 8); dynamic smem 2 * F * 8 * D halves
template <int D>
__device__ __forceinline__ void attn(const __half* __restrict__ q, const __half* __restrict__ k,
                                     const __half* __restrict__ v, __half* __restrict__ o, int F, int P, int H, int ldq,
                                     int ldk, int ldo, float sl2) {
    extern __shared__ __align__(16) __half sm[];
    const int hb = blockIdx.z * 8, nh = min(H - hb, 8), cw = nh * D;  // this block's heads and channels
    const long long r0 = (long long)blockIdx.y * F * P + blockIdx.x;  // frame 0's row of this position
    __half* ks = sm;
    __half* vs = sm + F * cw;
    const int nv = F * cw / 8, vr = cw / 8;
    for (int t = threadIdx.x; t < nv; t += blockDim.x) {
        const int f = t / vr, c = (t - f * vr) * 8;
        const long long row = r0 + (long long)f * P;
        *reinterpret_cast<uint4*>(ks + f * cw + c) = __ldg(reinterpret_cast<const uint4*>(k + row * ldk + hb * D + c));
        *reinterpret_cast<uint4*>(vs + f * cw + c) = __ldg(reinterpret_cast<const uint4*>(v + row * ldk + hb * D + c));
    }
    const int i = threadIdx.x & 31, h = threadIdx.x >> 5;
    const bool live = i < F && h < nh;
    float qr[D];
    if (live) {
        const __half* qp = q + (r0 + (long long)i * P) * ldq + (hb + h) * D;
#pragma unroll
        for (int d = 0; d < D; d += 8) {
            h8_to_f(__ldg(reinterpret_cast<const uint4*>(qp + d)), qr + d);
#pragma unroll
            for (int e = 0; e < 8; ++e) qr[d + e] *= sl2;
        }
    }
    __syncthreads();
    if (!live) return;
    float s[32], m = NEG_INF;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        if (j < F) {
            const __half* kr = ks + j * cw + h * D;
            float acc = 0.f, kf[8];
#pragma unroll
            for (int d = 0; d < D; d += 8) {
                h8_to_f(*reinterpret_cast<const uint4*>(kr + d), kf);
#pragma unroll
                for (int e = 0; e < 8; ++e) acc = fmaf(qr[d + e], kf[e], acc);
            }
            s[j] = acc;
            m = fmaxf(m, acc);
        }
    }
    float a[D], l = 0.f;
#pragma unroll
    for (int d = 0; d < D; ++d) a[d] = 0.f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        if (j < F) {
            const float p = exp2f(s[j] - m);
            l += p;
            const __half* vr2 = vs + j * cw + h * D;
            float vf[8];
#pragma unroll
            for (int d = 0; d < D; d += 8) {
                h8_to_f(*reinterpret_cast<const uint4*>(vr2 + d), vf);
#pragma unroll
                for (int e = 0; e < 8; ++e) a[d + e] = fmaf(p, vf[e], a[d + e]);
            }
        }
    }
    const float inv = 1.f / l;
    __half* op = o + (r0 + (long long)i * P) * ldo + (hb + h) * D;
#pragma unroll
    for (int d = 0; d < D; d += 8) {
#pragma unroll
        for (int e = 0; e < 8; ++e) a[d + e] *= inv;
        *reinterpret_cast<uint4*>(op + d) = f_to_h8(a + d);
    }
}

#define FA_ATTN(D)                                                                                                    \
    extern "C" __global__ void __launch_bounds__(256)                                                                 \
        fa_attn_hd##D(const __half* q, const __half* k, const __half* v, __half* o, int F, int P, int H, int ldq,     \
                      int ldk, int ldo, float sl2) {                                                                  \
        attn<D>(q, k, v, o, F, P, H, ldq, ldk, ldo, sl2);                                                             \
    }
FA_ATTN(8)
FA_ATTN(16)
FA_ATTN(24)
FA_ATTN(32)
FA_ATTN(40)
FA_ATTN(48)
FA_ATTN(64)

// S = 8, 16 or 32 lanes per row (C <= 256, 512, 1024), 256 / S rows per block; lane holds the 8-column vectors
// j * S + lane, j < 4 (16-byte loads and stores, so the narrow C = 64 rows still keep many loads in flight)
extern "C" __global__ void __launch_bounds__(256)
    fa_ln(const __half* __restrict__ x, int ldx, __half* __restrict__ y, int ldy, const __half* __restrict__ g,
          const __half* __restrict__ bt, const __half* __restrict__ pe, int P, int F, int M, int C, float eps, int S) {
    const int lane = threadIdx.x & (S - 1), row = blockIdx.x * (256 / S) + threadIdx.x / S, nv = C >> 3;
    const int r = min(row, M - 1);  // whole groups past M compute row M - 1 (the shuffles need every lane) and skip
    const uint4* xr = reinterpret_cast<const uint4*>(x + (long long)r * ldx);
    float v[4][8];
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        if (j * S + lane < nv) {
            h8_to_f(xr[j * S + lane], v[j]);
#pragma unroll
            for (int e = 0; e < 8; ++e) s += v[j][e];
        }
    for (int o = S >> 1; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float mean = s / C;
    float q = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        if (j * S + lane < nv) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float d = v[j][e] - mean;
                q = fmaf(d, d, q);
            }
        }
    for (int o = S >> 1; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    const float rstd = rsqrtf(q / C + eps);
    if (row >= M) return;
    const uint4* g8 = reinterpret_cast<const uint4*>(g);
    const uint4* b8 = reinterpret_cast<const uint4*>(bt);
    const uint4* p8 = pe ? reinterpret_cast<const uint4*>(pe + (long long)((row / P) % F) * C) : nullptr;
    uint4* yr = reinterpret_cast<uint4*>(y + (long long)row * ldy);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = j * S + lane;
        if (i < nv) {
            float gg[8], bb[8], o[8];
            h8_to_f(__ldg(g8 + i), gg);
            h8_to_f(__ldg(b8 + i), bb);
#pragma unroll
            for (int e = 0; e < 8; ++e) o[e] = (v[j][e] - mean) * rstd * gg[e] + bb[e];
            uint4 out = f_to_h8(o);
            if (p8) {
                float rf[8], pf[8];
                h8_to_f(out, rf);
                h8_to_f(__ldg(p8 + i), pf);
#pragma unroll
                for (int e = 0; e < 8; ++e) rf[e] += pf[e];
                out = f_to_h8(rf);
            }
            yr[i] = out;
        }
    }
}

// u [M, 2N] = [a | g] (row stride 2N), out [M, N]; N % 8 == 0, total = M * N / 8 < 2^31; one 8-column vector per
// thread
extern "C" __global__ void __launch_bounds__(256)
    fa_geglu(const __half* __restrict__ u, __half* __restrict__ out, long long total, int N) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const int nv = N >> 3, row = t / nv, c = (t - row * nv) * 8;
    const __half* ur = u + (long long)row * 2 * N + c;
    float a[8], g[8];
    h8_to_f(__ldg(reinterpret_cast<const uint4*>(ur)), a);
    h8_to_f(__ldg(reinterpret_cast<const uint4*>(ur + N)), g);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float x = g[e];
        const float ge = __half2float(__float2half_rn(x * 0.5f * (1.f + erff(x * 0.70710678118654752f))));
        a[e] *= ge;
    }
    *reinterpret_cast<uint4*>(out + (long long)row * N + c) = f_to_h8(a);
}

// partial sums of x (mean == null) or of (x - mean[n, g])^2 over the position chunk s of frame n, per group:
// part[(n * S + s) * G + g]. grid (S, N), block (C / 8) * R threads (R rows at a time); smem R * C floats.
extern "C" __global__ void __launch_bounds__(256)
    fa_gn_part(const __half* __restrict__ x, int P, int C, int G, int S, const float* __restrict__ mean,
               float* __restrict__ part) {
    extern __shared__ float red[];
    const int vr = C >> 3, R = blockDim.x / vr, n = blockIdx.y, s = blockIdx.x;
    const int cv = threadIdx.x % vr, r = threadIdx.x / vr, cg = C / G;
    const int chunk = (P + S - 1) / S, p0 = s * chunk, p1 = min(P, p0 + chunk);
    float acc[8], mu[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        acc[e] = 0.f;
        mu[e] = mean ? mean[n * G + (cv * 8 + e) / cg] : 0.f;
    }
    const __half* xn = x + (long long)n * P * C + cv * 8;
    for (int p = p0 + r; p < p1; p += R) {
        float f[8];
        h8_to_f(__ldg(reinterpret_cast<const uint4*>(xn + (long long)p * C)), f);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (mean) {
                const float d = f[e] - mu[e];
                acc[e] = fmaf(d, d, acc[e]);
            } else {
                acc[e] += f[e];
            }
        }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) red[r * C + cv * 8 + e] = acc[e];
    __syncthreads();
    for (int g = threadIdx.x; g < G; g += blockDim.x) {
        float t = 0.f;
        for (int rr = 0; rr < R; ++rr)
            for (int c = g * cg; c < (g + 1) * cg; ++c) t += red[rr * C + c];
        part[((long long)n * S + s) * G + g] = t;
    }
}

// stage 0: mean[n, g] = sum / cnt. stage 1: var = sum / cnt, a = rstd * gamma, b = beta - a * mean ([N, C] fp32).
// grid N, block >= G threads
extern "C" __global__ void fa_gn_final(const float* __restrict__ part, int S, int G, int C, float cnt, float eps,
                                       float* __restrict__ mean, const __half* __restrict__ gamma,
                                       const __half* __restrict__ beta, float* __restrict__ a, float* __restrict__ b,
                                       int stage) {
    const int n = blockIdx.x, g = threadIdx.x;
    if (g >= G) return;
    float t = 0.f;
    for (int s = 0; s < S; ++s) t += part[((long long)n * S + s) * G + g];
    if (stage == 0) {
        mean[n * G + g] = t / cnt;
        return;
    }
    const float rstd = rsqrtf(t / cnt + eps), mu = mean[n * G + g];
    const int cg = C / G;
    for (int c = g * cg; c < (g + 1) * cg; ++c) {
        const float sc = rstd * __half2float(gamma[c]);
        a[n * C + c] = sc;
        b[n * C + c] = -sc * mu + __half2float(beta[c]);
    }
}

// y[n, p, c] = x * a[n, c] + b[n, c]; one 8-channel vector per thread
extern "C" __global__ void __launch_bounds__(256)
    fa_gn_apply(const __half* __restrict__ x, __half* __restrict__ y, const float* __restrict__ a,
                const float* __restrict__ b, int P, int C, long long total) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= total) return;
    const int vr = C >> 3;
    const long long row = t / vr;
    const int c = (int)(t - row * vr) * 8;
    const int n = (int)(row / P);
    float f[8];
    h8_to_f(__ldg(reinterpret_cast<const uint4*>(x + row * C + c)), f);
#pragma unroll
    for (int e = 0; e < 8; ++e) f[e] = fmaf(f[e], a[n * C + c + e], b[n * C + c + e]);
    *reinterpret_cast<uint4*>(y + row * C + c) = f_to_h8(f);
}
