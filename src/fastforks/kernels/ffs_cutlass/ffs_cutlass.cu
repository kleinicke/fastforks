// Fast-FoundationStereo max kernels: fused 2-D / 3-D convolutions (`fused_conv.h`; bias + activation + residual in the
// epilogue, output into a channel slice) and the network's elementwise / reduction kernels (cost
// volume, geometry lookup, GRU gates, classifier soft-argmax, trilinear upsample-add, context upsample, row LayerNorm,
// stem conv, input packing). The problem size is a runtime argument.
// Origin: our Fast-FoundationStereo fork (exp 003 attempt/trtgap c9f070b, csrc/ffs_fused.cu), with the torch glue removed
// (C entry points, the caller allocates).
//
//   conv: y = act(conv(x, w) + bias[k] (+ res[n, p, q, k]))   x, res: NHWC / NDHWC fp16 (packed), w: K(T)RSC fp16,
//         y: [M, ldy] (ldy >= K, channel slice of a wider buffer), C % 8 == 0 and K % 8 == 0; 3-D convs optionally
//         multiply by a depth-broadcast gate[n, p, q, k] after the activation
//   act: see `activate`
// Entry points return 0 (ran), 1 (geometry not supported), -1 (unknown tile), 2 / 3 (CUDA error).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

struct EpiArgs {
    const __half* res;    // [M, K] or null
    __half* y;            // [M, ldy]
    int act;
    int ldy;
    // optional gate (3-D convs): y = act(...) * gate[n, p, q, k], gate [N, P, Q, K] broadcast over the depth;
    // output row r = (n Z + z) P Q + p Q + q -> gate row n P Q + p Q + q
    const __half* gate = nullptr;
    int gZPQ = 1, gPQ = 1;
};

#define FEW_CHANNELS  // the zero-padded RGB of a stem
#define VOLUME
#include "fused_conv.h"

static int launch_status() { return cudaGetLastError() == cudaSuccess ? 0 : 3; }

// ------------------------------------------------------------------------------------------------ fused convolutions
DEVICE void store(EpiArgs const& a, long long p, int n, int N, float (&v)[8]) {
    if (a.res) add(v, at8(a.res + p * N + n));
    activate(v, a.act);
    if (a.gate) mul(v, at8(a.gate + (int(p) / a.gZPQ * a.gPQ + int(p) % a.gPQ) * (long long)N + n));
    put8(a.y + p * a.ldy + n, pack(v));
}

// x [N,D,H,W,C], w [K,T,R,S,C] (geometry g: see `conv3d`), res [N,Z,P,Q,K] (packed) or null, gate [N,P,Q,K] (packed) or
// null, y [N,Z,P,Q,ldy]
extern "C" int ffs_conv(int cfg, const void* x, const void* w, const int* g, const void* bias, const void* res,
                        const void* gate, void* y, int ldy, int act, void* stream) {
    const Conv p = conv3d(x, w, g, bias);
    EpiArgs e{(const __half*)res, (__half*)y, act, ldy};
    if (gate) { e.gate = (const __half*)gate; e.gZPQ = p.O * p.P * p.Q; e.gPQ = p.P * p.Q; }
    return run_conv(cfg, p, e, (cudaStream_t)stream);
}

// ------------------------------------------------------------------------------------------------ feature kernels
// network input: fp32 / fp16 NCHW (packed) -> fp16 NHWC with channels zero-padded to 8 (stem conv C 3 -> 8)
template <class T>
__global__ void input_nhwc8_k(const T* __restrict__ x, __half* __restrict__ y, int C, long long HW, long long total) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= total) return;
    long long n = i / HW, hw = i % HW;
    __align__(16) __half o[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) o[c] = c < C ? __float2half((float)x[(n * C + c) * HW + hw]) : __float2half(0.f);
    reinterpret_cast<uint4*>(y)[i] = *reinterpret_cast<uint4*>(o);
}

extern "C" int ffs_input_nhwc8(const void* x, int fp32, void* y, int N, int C, int H, int W, void* stream) {
    if (C > 8) return 1;
    long long total = (long long)N * H * W;
    cudaStream_t st = (cudaStream_t)stream;
    unsigned blocks = (unsigned)((total + 255) / 256);
    if (fp32)
        input_nhwc8_k<float><<<blocks, 256, 0, st>>>((const float*)x, (__half*)y, C, (long long)H * W, total);
    else
        input_nhwc8_k<__half><<<blocks, 256, 0, st>>>((const __half*)x, (__half*)y, C, (long long)H * W, total);
    return launch_status();
}

// direct conv for a C == 8 input with few output channels (K <= 16): one thread = 8 output channels of one pixel;
// weights [K/8][R][S][8 in][8 out] in shared memory
__global__ void stem_c8_k(const __half* __restrict__ x, const __half* __restrict__ wt, const __half* __restrict__ b,
                          __half* __restrict__ y, int N, int H, int W, int K8, int P, int Q, int R, int S, int sh,
                          int sw, int ph, int pw, int act) {
    extern __shared__ __half ws[];
    int nw = K8 * R * S * 64;
    for (int i = threadIdx.x; i < nw; i += blockDim.x) ws[i] = wt[i];
    __syncthreads();
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    long long total = (long long)N * P * Q * K8;
    if (i >= total) return;
    int kg = i % K8; long long t = i / K8; int q = t % Q; t /= Q; int p = t % P; int n = t / P;
    float acc[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = b ? __half2float(b[kg * 8 + k]) : 0.f;
    for (int r = 0; r < R; ++r) {
        int h = p * sh - ph + r; if (h < 0 || h >= H) continue;
        for (int s2 = 0; s2 < S; ++s2) {
            int ww = q * sw - pw + s2; if (ww < 0 || ww >= W) continue;
            uint4 v = __ldg(reinterpret_cast<const uint4*>(x + (((long long)n * H + h) * W + ww) * 8));
            const __half* hv = reinterpret_cast<const __half*>(&v);
            const __half* wp = ws + ((kg * R + r) * S + s2) * 64;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                float xv = __half2float(hv[c]);
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[k] += xv * __half2float(wp[c * 8 + k]);
            }
        }
    }
    activate(acc, act);
    reinterpret_cast<uint4*>(y)[i] = pack(acc);
}

// wt: [K/8][R][S][8 in][8 out]; y [N,P,Q,K] packed
extern "C" int ffs_stem_c8(const void* x, const void* wt, const void* b, void* y, int N, int H, int W, int K, int R,
                           int S, int ph, int pw, int sh, int sw, int act, void* stream) {
    if (K % 8 || K > 16) return 1;
    int P = (H + 2 * ph - R) / sh + 1, Q = (W + 2 * pw - S) / sw + 1;
    long long total = (long long)N * P * Q * (K / 8);
    int smem = K * R * S * 8 * 2;
    if (smem > 48 * 1024) return 1;
    stem_c8_k<<<(unsigned)((total + 127) / 128), 128, smem, (cudaStream_t)stream>>>(
        (const __half*)x, (const __half*)wt, (const __half*)b, (__half*)y, N, H, W, K / 8, P, Q, R, S, sh, sw, ph, pw,
        act);
    return launch_status();
}

// LayerNorm over the last dim of a packed [R, C] fp16 tensor (C % 8 == 0, C <= 512): 8 lanes per row, fp32 statistics
// (two-pass in registers), affine (= F.layer_norm); l2: y = x / max(||x||_2, eps) (= F.normalize), no affine
__global__ void ln_rows_k(const __half* __restrict__ x, const __half* __restrict__ w, const __half* __restrict__ b,
                          __half* __restrict__ y, long long R, int C, float eps, int l2) {
    long long row = (blockIdx.x * (long long)blockDim.x + threadIdx.x) / 8;
    int lane = threadIdx.x % 8;
    bool ok = row < R;
    const uint4* xr = reinterpret_cast<const uint4*>(x + (ok ? row : 0) * C);
    int n8 = C / 8;
    float v[64];
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int c8 = lane + j * 8;
        if (c8 < n8 && ok) {
            uint4 q = __ldg(xr + c8);
            const __half* h = reinterpret_cast<const __half*>(&q);
#pragma unroll
            for (int t = 0; t < 8; ++t) { v[j * 8 + t] = __half2float(h[t]); s += v[j * 8 + t]; }
        } else {
#pragma unroll
            for (int t = 0; t < 8; ++t) v[j * 8 + t] = 0.f;
        }
    }
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o, 8);
    float mean = l2 ? 0.f : s / C, q2 = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int c8 = lane + j * 8;
        if (c8 < n8) {
#pragma unroll
            for (int t = 0; t < 8; ++t) { float d = v[j * 8 + t] - mean; q2 += d * d; }
        }
    }
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) q2 += __shfl_xor_sync(0xffffffff, q2, o, 8);
    float rs = l2 ? 1.f / fmaxf(sqrtf(q2), eps) : rsqrtf(q2 / C + eps);
    if (!ok) return;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int c8 = lane + j * 8;
        if (c8 < n8) {
            __align__(16) __half o[8];
            if (l2) {
#pragma unroll
                for (int t = 0; t < 8; ++t) o[t] = __float2half(v[j * 8 + t] * rs);
            } else {
                uint4 wq = __ldg(reinterpret_cast<const uint4*>(w) + c8), bq = __ldg(reinterpret_cast<const uint4*>(b) + c8);
                const __half* wh = reinterpret_cast<const __half*>(&wq);
                const __half* bh = reinterpret_cast<const __half*>(&bq);
#pragma unroll
                for (int t = 0; t < 8; ++t)
                    o[t] = __float2half((v[j * 8 + t] - mean) * rs * __half2float(wh[t]) + __half2float(bh[t]));
            }
            reinterpret_cast<uint4*>(y + row * C)[c8] = *reinterpret_cast<uint4*>(o);
        }
    }
}

extern "C" int ffs_ln_rows(const void* x, const void* w, const void* b, void* y, long long R, int C, float eps, int l2,
                           void* stream) {
    if (C % 8 || C > 512 || (!l2 && (!w || !b))) return 1;
    long long th = R * 8;
    ln_rows_k<<<(unsigned)((th + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (const __half*)x, (const __half*)w, (const __half*)b, (__half*)y, R, C, eps, l2);
    return launch_status();
}

// ------------------------------------------------------------------------------------------------ cost volume
// cat([group-wise correlation volume, concat volume], channels) in NDHWC: out[b, d, h, w, :] =
//   [ sum_c nl[b,h,w,g*Cg+c] * nr[b,h,w-d,g*Cg+c] (g < G) | L[b,h,w,:] | R[b,h,w-d,:] ]   (w - d < 0: gwc and R parts 0)
// nl / nr: features [B, H, W, G*Cg] fp16 (norm: group-normalized in the kernel, F.normalize in fp32 rounded to fp16);
// L / R: [B, H, W, Cc] fp16. fp32 accumulation. Block = (b, h, tile of TW columns); feature rows staged in smem.
template <int TW>
__global__ void build_volume_k(const __half* __restrict__ nl, const __half* __restrict__ nr,
                               const __half* __restrict__ L, const __half* __restrict__ R, __half* __restrict__ out,
                               int B, int H, int W, int D, int G, int Cg, int Cc, int norm) {
    extern __shared__ __half sm[];
    int CF = G * Cg, S = CF + 2;  // S: row stride in shared memory, an odd number of words (no bank conflicts)
    int w0 = blockIdx.x * TW; int h = blockIdx.y; int b = blockIdx.z;
    int nr_cols = TW + D - 1;
    __half* sl = sm;
    __half* sr = sm + TW * S;
    long long rowbase = ((long long)b * H + h) * W;
    for (int i = threadIdx.x; i < TW * CF / 2; i += blockDim.x) {
        int wl = (i * 2) / CF, c = (i * 2) % CF; int w = w0 + wl;
        __half2 v = w < W ? *reinterpret_cast<const __half2*>(nl + (rowbase + w) * CF + c) : __float2half2_rn(0.f);
        *reinterpret_cast<__half2*>(sl + wl * S + c) = v;
    }
    for (int i = threadIdx.x; i < nr_cols * CF / 2; i += blockDim.x) {
        int wr = (i * 2) / CF, c = (i * 2) % CF; int w = w0 - D + 1 + wr;
        __half2 v = (w >= 0 && w < W) ? *reinterpret_cast<const __half2*>(nr + (rowbase + w) * CF + c)
                                      : __float2half2_rn(0.f);
        *reinterpret_cast<__half2*>(sr + wr * S + c) = v;
    }
    __syncthreads();
    if (norm) {
        for (int j = threadIdx.x; j < (TW + nr_cols) * G; j += blockDim.x) {
            int row = j / G, g = j % G;
            __half* v = (row < TW ? sl + row * S : sr + (row - TW) * S) + g * Cg;
            float ss = 0.f;
            for (int c = 0; c < Cg; ++c) { float f = __half2float(v[c]); ss += f * f; }
            float inv = 1.f / fmaxf(sqrtf(ss), 1e-12f);
            for (int c = 0; c < Cg; ++c) v[c] = __float2half(__half2float(v[c]) * inv);
        }
        __syncthreads();
    }
    int Ctot = G + 2 * Cc;
    for (int j = threadIdx.x; j < TW * D; j += blockDim.x) {
        int wl = j % TW, d = j / TW; int w = w0 + wl;
        if (w >= W) continue;
        __half* o = out + ((((long long)b * D + d) * H + h) * W + w) * Ctot;
        bool valid = w - d >= 0;
        const __half* a = sl + wl * S;
        const __half* r = sr + (wl - d + D - 1) * S;
        __align__(16) __half ob[64];
        for (int g = 0; g < G; ++g) {
            float acc = 0.f;
            if (valid) {
                for (int c = 0; c < Cg; c += 2) {
                    float2 x = __half22float2(*reinterpret_cast<const __half2*>(a + g * Cg + c));
                    float2 y = __half22float2(*reinterpret_cast<const __half2*>(r + g * Cg + c));
                    acc += x.x * y.x + x.y * y.y;
                }
            }
            ob[g] = __float2half(acc);
        }
        const __half* lp = L + (rowbase + w) * Cc;
        const __half* rp = R + (rowbase + w - d) * Cc;
        for (int c = 0; c < Cc; ++c) {
            ob[G + c] = lp[c];
            ob[G + Cc + c] = valid ? rp[c] : __float2half(0.f);
        }
        for (int c = 0; c < Ctot; c += 8) *reinterpret_cast<uint4*>(o + c) = *reinterpret_cast<const uint4*>(ob + c);
    }
}

// out [B, D, H, W, G + 2 Cc] packed; (G + 2 Cc) % 8 == 0, <= 64; Cg even
extern "C" int ffs_build_volume(const void* nl, const void* nr, const void* L, const void* R, void* out, int B, int H,
                                int W, int D, int G, int Cg, int Cc, int norm, void* stream) {
    constexpr int TW = 32;
    if (Cg % 2 || (G + 2 * Cc) % 8 || G + 2 * Cc > 64) return 1;
    size_t smem = (size_t)(TW + TW + D - 1) * (G * Cg + 2) * 2;
    static int attr[64] = {};
    if (!smem_attr((const void*)build_volume_k<TW>, (int)smem, attr)) return 2;
    dim3 grid((W + TW - 1) / TW, H, B);
    build_volume_k<TW><<<grid, 256, smem, (cudaStream_t)stream>>>((const __half*)nl, (const __half*)nr,
                                                                  (const __half*)L, (const __half*)R, (__half*)out, B,
                                                                  H, W, D, G, Cg, Cc, norm);
    return launch_status();
}

// y = trilinear_upsample(x, size of r, align_corners=False) + r   (NDHWC fp16, C % 8 == 0; PyTorch source-index rule)
__device__ __forceinline__ void src_idx(int o, int in, int out, int& i0, int& i1, float& l) {
    float sc = (float)in / (float)out;
    float s = fmaxf(sc * (o + 0.5f) - 0.5f, 0.f);
    i0 = min((int)s, in - 1); i1 = min(i0 + 1, in - 1); l = s - (float)i0;
}

__global__ void up3_add_k(const __half* __restrict__ x, const __half* __restrict__ r, __half* __restrict__ y, int B,
                          int C8, int Di, int Hi, int Wi, int Do, int Ho, int Wo) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    long long tot = (long long)B * Do * Ho * Wo * C8;
    if (i >= tot) return;
    int c = i % C8; long long p = i / C8;
    int w = p % Wo; int h = (p / Wo) % Ho; int d = (p / ((long long)Wo * Ho)) % Do;
    int b = p / ((long long)Wo * Ho * Do);
    int d0, d1, h0, h1, w0, w1; float ld, lh, lw;
    src_idx(d, Di, Do, d0, d1, ld); src_idx(h, Hi, Ho, h0, h1, lh); src_idx(w, Wi, Wo, w0, w1, lw);
    float acc[8];
    uint4 rv = __ldg(reinterpret_cast<const uint4*>(r) + i);
    const __half* rh = reinterpret_cast<const __half*>(&rv);
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = 0.f;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        int dd = (t & 4) ? d1 : d0, hh = (t & 2) ? h1 : h0, ww = (t & 1) ? w1 : w0;
        float wt = ((t & 4) ? ld : 1.f - ld) * ((t & 2) ? lh : 1.f - lh) * ((t & 1) ? lw : 1.f - lw);
        uint4 v = __ldg(reinterpret_cast<const uint4*>(x + ((((long long)b * Di + dd) * Hi + hh) * Wi + ww) * C8 * 8) + c);
        const __half* vh = reinterpret_cast<const __half*>(&v);
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] += wt * __half2float(vh[k]);
    }
    __align__(16) __half o[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = __float2half(__half2float(__float2half(acc[k])) + __half2float(rh[k]));
    reinterpret_cast<uint4*>(y)[i] = *reinterpret_cast<uint4*>(o);
}

// x [B, Di, Hi, Wi, C], r / y [B, Do, Ho, Wo, C] packed (y may alias r)
extern "C" int ffs_up3_add(const void* x, const void* r, void* y, int B, int C, int Di, int Hi, int Wi, int Do, int Ho,
                           int Wo, void* stream) {
    if (C % 8) return 1;
    long long tot = (long long)B * Do * Ho * Wo * (C / 8);
    up3_add_k<<<(unsigned)((tot + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (const __half*)x, (const __half*)r, (__half*)y, B, C / 8, Di, Hi, Wi, Do, Ho, Wo);
    return launch_status();
}

// classifier tail: cost[d] = bias + o[d][1] + o[d-1][0] + o[d+1][2] (the 3 disparity taps of a 3x3x3 conv computed as
// output channels of one 2-D conv, o: [B, D, H, W, 8] fp16), then softmax over d and soft-argmax (fp32):
// disp[b, h, w] = sum_d softmax(cost)_d * d
__global__ void cls_regress_k(const __half* __restrict__ o, float* __restrict__ disp, int B, int D, long long HW,
                              float bias) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= B * HW) return;
    long long b = i / HW, p = i % HW;
    const uint4* base = reinterpret_cast<const uint4*>(o) + b * D * HW + p;
    float mx = -1e30f, se = 0.f, acc = 0.f;
    uint4 prev, cur = __ldg(base), nxt;
    for (int d = 0; d < D; ++d) {
        if (d + 1 < D) nxt = __ldg(base + (long long)(d + 1) * HW);
        const __half* c = reinterpret_cast<const __half*>(&cur);
        float v = bias + __half2float(c[1]);
        if (d > 0) v += __half2float(reinterpret_cast<const __half*>(&prev)[0]);
        if (d + 1 < D) v += __half2float(reinterpret_cast<const __half*>(&nxt)[2]);
        if (v > mx) { float sc = __expf(mx - v); se *= sc; acc *= sc; mx = v; }
        float e = __expf(v - mx); se += e; acc += e * d;
        prev = cur; cur = nxt;
    }
    disp[i] = acc / se;
}

extern "C" int ffs_cls_regress(const void* o, void* disp, int B, int D, long long HW, float bias, void* stream) {
    long long n = B * HW;
    cls_regress_k<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>((const __half*)o, (float*)disp, B, D,
                                                                                  HW, bias);
    return launch_status();
}

// context_upsample(disp_low * scale, softmax(logits, 1)) (= unfold 3x3 zero-pad, nearest upsample, weighted sum):
// logits [B, 9, H4, W4] fp16 with strides (sb, sc, sy, sx), disp [B, h, w] fp32 -> out [B, H4, W4] fp32;
// low pixel = (y * h / H4, x * w / W4)
__global__ void ctx_up_k(const __half* __restrict__ lg, long long sb, long long sc, long long sy, long long sx,
                         const float* __restrict__ disp, float* __restrict__ out, int B, int H4, int W4, int h, int w,
                         float scale) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= (long long)B * H4 * W4) return;
    int x = i % W4; int y = (i / W4) % H4; int b = i / ((long long)W4 * H4);
    int yl = (int)(((long long)y * h) / H4), xl = (int)(((long long)x * w) / W4);
    const __half* l = lg + b * sb + y * sy + x * sx;
    float v[9], mx = -1e30f;
#pragma unroll
    for (int k = 0; k < 9; ++k) { v[k] = __half2float(l[k * sc]); mx = fmaxf(mx, v[k]); }
    float se = 0.f, acc = 0.f;
#pragma unroll
    for (int k = 0; k < 9; ++k) {
        float e = __expf(v[k] - mx); se += e;
        int yy = yl + k / 3 - 1, xx = xl + k % 3 - 1;
        float dv = (yy >= 0 && yy < h && xx >= 0 && xx < w) ? disp[((long long)b * h + yy) * w + xx] : 0.f;
        acc += e * dv;
    }
    out[i] = acc / se * scale;
}

extern "C" int ffs_ctx_up(const void* logits, long long sb, long long sc, long long sy, long long sx, const void* disp,
                          void* out, int B, int H4, int W4, int h, int w, float scale, void* stream) {
    long long n = (long long)B * H4 * W4;
    ctx_up_k<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (const __half*)logits, sb, sc, sy, sx, (const float*)disp, (float*)out, B, H4, W4, h, w, scale);
    return launch_status();
}

// ------------------------------------------------------------------------------------------------ GRU iteration
// Combined geometry lookup (2 levels: 1-D linear interpolation with zero padding along D of the geometry volume and
// along W of the all-pairs correlation) written straight into the NHWC rows of the padded motion-encoder input:
//   [geo l0 (k, c) | geo l1 (k, c) | corr l0 (k) | corr l1 (k) | zero pad]   (k = tap 0..2r, c = 0..Cw-1)
// One thread per (pixel, level, tap). Also writes disp (fp16) into an 8-channel buffer and a channel of mf.
// Level 1 is pooled from level 0 on the fly (pairwise means along D / W, rounded to fp16 like a stored level).
__global__ void geo_lookup_k(const __half* __restrict__ g0, const __half* __restrict__ c0,
                             const float* __restrict__ disp, __half* __restrict__ out, __half* __restrict__ d8,
                             __half* __restrict__ mf, int B, int H, int W, int D0, int W0, int Cg, int Cw, int K,
                             int ldo, int ldmf, int mfoff) {
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    long long P = (long long)B * H * W;
    if (i >= P * 2 * K) return;
    int k = i % K; int l = (i / K) % 2; long long p = i / (2 * K);
    int r = K / 2;
    long long hw = p % ((long long)H * W); int b = p / ((long long)H * W); int w = hw % W;
    float d = disp[p];
    float s = l ? 0.5f : 1.f;
    int Dn = l ? D0 / 2 : D0;
    float pos = d * s + (float)(k - r);
    float x0 = floorf(pos); float f = pos - x0; int i0 = (int)x0, i1 = i0 + 1;
    float w0 = (i0 >= 0 && i0 <= Dn - 1) ? 1.f - f : 0.f;
    float w1 = (i1 >= 0 && i1 <= Dn - 1) ? f : 0.f;
    i0 = min(max(i0, 0), Dn - 1); i1 = min(max(i1, 0), Dn - 1);
    __half* o = out + p * ldo + (long long)(l * K + k) * Cw;
    if (l == 1) {
        const __half* r0 = g0 + (((long long)b * D0 + 2 * i0) * H * W + hw) * Cg;
        const __half* r1 = g0 + (((long long)b * D0 + 2 * i1) * H * W + hw) * Cg;
        long long st = (long long)H * W * Cg;
        for (int c = 0; c < Cw; c += 4) {
            uint2 a = __ldg(reinterpret_cast<const uint2*>(r0 + c)), a2 = __ldg(reinterpret_cast<const uint2*>(r0 + st + c));
            uint2 bb = __ldg(reinterpret_cast<const uint2*>(r1 + c)), b2 = __ldg(reinterpret_cast<const uint2*>(r1 + st + c));
            const __half* ah = reinterpret_cast<const __half*>(&a); const __half* ah2 = reinterpret_cast<const __half*>(&a2);
            const __half* bh = reinterpret_cast<const __half*>(&bb); const __half* bh2 = reinterpret_cast<const __half*>(&b2);
            __align__(8) __half v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float pa = __half2float(__float2half(0.5f * (__half2float(ah[j]) + __half2float(ah2[j]))));
                float pb = __half2float(__float2half(0.5f * (__half2float(bh[j]) + __half2float(bh2[j]))));
                v[j] = __float2half(pa * w0 + pb * w1);
            }
            *reinterpret_cast<uint2*>(o + c) = *reinterpret_cast<uint2*>(v);
        }
    } else {
        const __half* r0 = g0 + (((long long)b * D0 + i0) * H * W + hw) * Cg;
        const __half* r1 = g0 + (((long long)b * D0 + i1) * H * W + hw) * Cg;
        for (int c = 0; c < Cw; c += 4) {
            uint2 a = __ldg(reinterpret_cast<const uint2*>(r0 + c)), bb = __ldg(reinterpret_cast<const uint2*>(r1 + c));
            const __half* ah = reinterpret_cast<const __half*>(&a); const __half* bh = reinterpret_cast<const __half*>(&bb);
            __align__(8) __half v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = __float2half(__half2float(ah[j]) * w0 + __half2float(bh[j]) * w1);
            *reinterpret_cast<uint2*>(o + c) = *reinterpret_cast<uint2*>(v);
        }
    }
    int Wn = l ? W0 / 2 : W0;
    pos = (float)w * s - d * s + (float)(k - r);
    x0 = floorf(pos); f = pos - x0; i0 = (int)x0; i1 = i0 + 1;
    w0 = (i0 >= 0 && i0 <= Wn - 1) ? 1.f - f : 0.f;
    w1 = (i1 >= 0 && i1 <= Wn - 1) ? f : 0.f;
    i0 = min(max(i0, 0), Wn - 1); i1 = min(max(i1, 0), Wn - 1);
    float cv0, cv1;
    const __half* cc = c0 + p * W0;
    if (l == 1) {
        cv0 = __half2float(__float2half(0.5f * (__half2float(cc[2 * i0]) + __half2float(cc[2 * i0 + 1]))));
        cv1 = __half2float(__float2half(0.5f * (__half2float(cc[2 * i1]) + __half2float(cc[2 * i1 + 1]))));
    } else {
        cv0 = __half2float(cc[i0]); cv1 = __half2float(cc[i1]);
    }
    out[p * ldo + 2 * K * Cw + l * K + k] = __float2half(cv0 * w0 + cv1 * w1);
    if (l == 0 && k == 0) {
        __half dh = __float2half(d);
        if (d8) d8[p * 8] = dh;
        if (mf) mf[p * ldmf + mfoff] = dh;
    }
}

// g0 [B, D0, H, W, Cg] (Cw of Cg channels used), c0 [B, H, W, W0], disp [B, H, W] fp32; out [B, H, W, ldo]
// (ldo >= 2 K (Cw + 1)); d8 [B, H, W, 8] / mf [B, H, W, ldmf] or null
extern "C" int ffs_geo_lookup(const void* g0, const void* c0, const void* disp, void* out, void* d8, void* mf, int B,
                              int H, int W, int D0, int W0, int Cg, int Cw, int K, int ldo, int ldmf, int mfoff,
                              void* stream) {
    if (Cg % 4 || Cw % 4 || Cw > Cg || ldo < 2 * K * (Cw + 1)) return 1;
    long long total = (long long)B * H * W * 2 * K;
    geo_lookup_k<<<(unsigned)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (const __half*)g0, (const __half*)c0, (const float*)disp, (__half*)out, (__half*)d8, (__half*)mf, B, H, W, D0,
        W0, Cg, Cw, K, ldo, ldmf, mfoff);
    return launch_status();
}

// GRU step 1: q inputs [r*h | x] of the small (1x1) and large (3x3) GRU. zr*: [P, 2 Hd] (z | r, sigmoid applied),
// h [P, Hd], hx [P, ldhx] (x in channels 0..Cx-1), qs / ql [P, Hd + Cx]. 8 channels per thread.
__global__ void gru_rh_k(const __half* __restrict__ zrs, const __half* __restrict__ zrl, const __half* __restrict__ h,
                         const __half* __restrict__ hx, __half* __restrict__ qs, __half* __restrict__ ql, long long P,
                         int Hd, int Cx, int ldhx) {
    int n8 = (Hd + Cx) / 8;
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= P * n8) return;
    int c = (i % n8) * 8; long long p = i / n8;
    int ldq = Hd + Cx;
    if (c < Hd) {
        uint4 hv = __ldg(reinterpret_cast<const uint4*>(h + p * Hd + c));
        uint4 rs = __ldg(reinterpret_cast<const uint4*>(zrs + p * 2 * Hd + Hd + c));
        uint4 rl = __ldg(reinterpret_cast<const uint4*>(zrl + p * 2 * Hd + Hd + c));
        __half2* a = reinterpret_cast<__half2*>(&hv);
        __half2* bs = reinterpret_cast<__half2*>(&rs);
        __half2* bl = reinterpret_cast<__half2*>(&rl);
        __align__(16) __half2 os[4], ol[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) { os[j] = __hmul2(a[j], bs[j]); ol[j] = __hmul2(a[j], bl[j]); }
        *reinterpret_cast<uint4*>(qs + p * ldq + c) = *reinterpret_cast<uint4*>(os);
        *reinterpret_cast<uint4*>(ql + p * ldq + c) = *reinterpret_cast<uint4*>(ol);
    } else {
        uint4 xv = __ldg(reinterpret_cast<const uint4*>(hx + p * ldhx + c - Hd));
        *reinterpret_cast<uint4*>(qs + p * ldq + c) = xv;
        *reinterpret_cast<uint4*>(ql + p * ldq + c) = xv;
    }
}

extern "C" int ffs_gru_rh(const void* zrs, const void* zrl, const void* h, const void* hx, void* qs, void* ql,
                          long long P, int Hd, int Cx, int ldhx, void* stream) {
    if (Hd % 8 || Cx % 8 || ldhx % 8) return 1;
    long long total = P * ((Hd + Cx) / 8);
    gru_rh_k<<<(unsigned)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (const __half*)zrs, (const __half*)zrl, (const __half*)h, (const __half*)hx, (__half*)qs, (__half*)ql, P, Hd,
        Cx, ldhx);
    return launch_status();
}

// GRU step 2: h' = att * ((1-zs) h + zs qs) + (1-att) * ((1-zl) h + zl ql)  (qs / ql: tanh applied; each branch
// rounded to fp16); writes h (in place) and the h channels of hx (offset hxoff).
__global__ void gru_out_k(const __half* __restrict__ zrs, const __half* __restrict__ zrl,
                          const __half* __restrict__ qs, const __half* __restrict__ ql,
                          const __half* __restrict__ att, __half* __restrict__ h, __half* __restrict__ hx,
                          long long P, int Hd, int ldhx, int hxoff) {
    int n8 = Hd / 8;
    long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= P * n8) return;
    int c = (i % n8) * 8; long long p = i / n8;
    float a = __half2float(att[p]);
    uint4 hv = *reinterpret_cast<const uint4*>(h + p * Hd + c);
    uint4 zs = __ldg(reinterpret_cast<const uint4*>(zrs + p * 2 * Hd + c));
    uint4 zl = __ldg(reinterpret_cast<const uint4*>(zrl + p * 2 * Hd + c));
    uint4 vs = __ldg(reinterpret_cast<const uint4*>(qs + p * Hd + c));
    uint4 vl = __ldg(reinterpret_cast<const uint4*>(ql + p * Hd + c));
    const __half* H_ = reinterpret_cast<const __half*>(&hv);
    const __half* ZS = reinterpret_cast<const __half*>(&zs);
    const __half* ZL = reinterpret_cast<const __half*>(&zl);
    const __half* QS = reinterpret_cast<const __half*>(&vs);
    const __half* QL = reinterpret_cast<const __half*>(&vl);
    __align__(16) __half o[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float hh = __half2float(H_[j]);
        float s_ = __half2float(__float2half((1.f - __half2float(ZS[j])) * hh + __half2float(ZS[j]) * __half2float(QS[j])));
        float l_ = __half2float(__float2half((1.f - __half2float(ZL[j])) * hh + __half2float(ZL[j]) * __half2float(QL[j])));
        o[j] = __float2half(s_ * a + l_ * (1.f - a));
    }
    *reinterpret_cast<uint4*>(h + p * Hd + c) = *reinterpret_cast<uint4*>(o);
    *reinterpret_cast<uint4*>(hx + p * ldhx + hxoff + c) = *reinterpret_cast<uint4*>(o);
}

extern "C" int ffs_gru_out(const void* zrs, const void* zrl, const void* qs, const void* ql, const void* att, void* h,
                           void* hx, long long P, int Hd, int ldhx, int hxoff, void* stream) {
    if (Hd % 8 || ldhx % 8 || hxoff % 8) return 1;
    long long total = P * (Hd / 8);
    gru_out_k<<<(unsigned)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (const __half*)zrs, (const __half*)zrl, (const __half*)qs, (const __half*)ql, (const __half*)att, (__half*)h,
        (__half*)hx, P, Hd, ldhx, hxoff);
    return launch_status();
}
