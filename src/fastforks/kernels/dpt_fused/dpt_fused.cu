// Fused fp16 GEMMs / convolutions for DINOv2 ViT + DPT head networks (Depth Anything V2), ported from our mono-depth fork
// (exp 004 attempt/trtgap mfs_fused.cu / mono_kernels.cu) to a plain C API.
//
// The GEMM and convolution of `fused_conv.h`, compiled once: the problem size is a runtime argument, the caller picks a
// tile (`_gemm.tile`). The epilogue finishes each vector of 8 output channels from registers:
//
//   v = act((acc + bias[n]) * scale[n] + res[p, n] + res2[p, n])      (every term optional)
//   y[p, n] = v;  y2[p, n] = relu(v) if y2                            (row strides ldy / ldy2 / lres / lres2)
//   act: a code of `fused_conv.h`
//   shuffle (sh > 0): deconvolution with kernel == stride as a GEMM: row p = (b, h, w) of a [B, H, W] grid, column
//   n = (a, c, k) with a < sh, c < sw, k < cout -> y[((b * H + h) * sh + a) * (W * sw) + w * sw + c, k] (NHWC, ldy)
//   ph, pw > 0: y2 (with a shuffle: y) is a [B, ph + 2, pw + 2, C] map whose 1-pixel border replicates the edge, the input of a
//   padding_mode="replicate" 3x3 conv
//
// y may alias res / res2 (in-place residual): a thread loads the residuals of its 8 channels before it writes them.
// GEMM: x [M, K] (row stride lda), w [N, K] row-major. Conv: x NHWC [N, H, W, C], w [K, R, S, C], output NHWC.
// Requirements (checked, status 1 otherwise): C, K, lda, row strides % 8 == 0, 16-byte aligned pointers.
// Status: 0 ran, 1 geometry not supported, 2 / 3 CUDA error, -1 unknown configuration.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

struct EpiArgs {
    const __half* bias;  // [N] or null
    const float* scale;  // [N] or null (applied to acc + bias, before the residuals)
    const __half* res;   // [M, lres] or null
    int lres;
    const __half* res2;  // [M, lres2] or null
    int lres2;
    __half* y;  // or null with y2
    int ldy;
    __half* y2;  // relu(v) or null
    int ldy2;
    int act;
    int sh, sw, gh, gw, cout;  // pixel shuffle (sh > 0): sh x sw blocks of a gh x gw grid, cout channels
    int ph, pw;  // the padded map's inner grid, or 0
};

#include "fused_conv.h"

static bool al16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; }

static bool epi_ok(EpiArgs const& e, int N) {
    if (!(e.y || e.y2) || !al16(e.y) || !al16(e.bias) || !al16(e.scale) || !al16(e.res) || !al16(e.res2) || !al16(e.y2)) return false;
    if (N % 8 || e.ldy % 8 || (e.res && e.lres % 8) || (e.res2 && e.lres2 % 8) || (e.y2 && e.ldy2 % 8)) return false;
    if (e.sh > 0 && (!e.y || e.cout % 8 || N != e.sh * e.sw * e.cout || e.res || e.res2 || e.y2)) return false;
    return e.sh > 0 || !e.y || e.ldy >= N;
}

// 8 channels of pixel q of a [B, H, W] grid -> a replicate-padded [B, H + 2, W + 2, ld] map; border pixels store 2 or 4 copies
DEVICE void put_padded(__half* to, int q, int c, int ld, int H, int W, uint4 v) {
    const int b = q / (H * W), r = q - b * (H * W), i = r / W, j = r - i * W;
    for (int y = i ? i + 1 : 0; y <= (i == H - 1 ? H + 1 : i + 1); ++y)
        for (int x = j ? j + 1 : 0; x <= (j == W - 1 ? W + 1 : j + 1); ++x)
            put8(to + ((b * (H + 2) + y) * (long long)(W + 2) + x) * ld + c, v);
}

DEVICE void store(EpiArgs const& a, long long p, int n, int N, float (&v)[8]) {
    if (a.res) add(v, at8(a.res + p * a.lres + n));
    if (a.res2) add(v, at8(a.res2 + p * a.lres2 + n));
    activate(v, a.act);
    if (a.y) {
        int q = p, c = n;
        if (a.sh > 0) {  // deconvolution pixel shuffle
            const int g = a.gh * a.gw, b = q / g, r = q - b * g, h = r / a.gw, w = r - h * a.gw;
            const int blk = n / a.cout, i = blk / a.sw, j = blk - i * a.sw;
            c = n - blk * a.cout;
            q = ((b * a.gh + h) * a.sh + i) * (a.gw * a.sw) + w * a.sw + j;
        }
        if (a.sh > 0 && a.ph) put_padded(a.y, q, c, a.ldy, a.ph, a.pw, pack(v));
        else put8(a.y + (long long)q * a.ldy + c, pack(v));
    }
    if (a.y2) {
        activate(v, 1);
        if (a.ph) put_padded(a.y2, p, n, a.ldy2, a.ph, a.pw, pack(v));
        else put8(a.y2 + p * a.ldy2 + n, pack(v));
    }
}

// g: N, H, W, C, K, R, S, pad_h, pad_w, stride_h, stride_w; output N x P x Q x K through the epilogue
extern "C" int dpt_conv(int cfg, const void* x, const void* w, const int* g, const EpiArgs* e, void* stream) {
    int N = g[0], H = g[1], W = g[2], C = g[3], K = g[4], R = g[5], S = g[6], ph = g[7], pw = g[8], sh = g[9], sw = g[10];
    if (C % 8 || K % 8 || !al16(x) || !al16(w) || e->sh > 0 || !epi_ok(*e, K)) return 1;
    const Conv p = conv2d(x, w, N, H, W, C, K, R, S, ph, pw, sh, sw, e->bias, e->scale);
    if (e->ph && (e->ph != p.P || e->pw != p.Q)) return 1;
    return run_conv(cfg, p, *e, (cudaStream_t)stream);
}

// ---------------------------------------------------------------- GEMM y[M, N] = epilogue(x[M, K] @ w[N, K]^T)
extern "C" int dpt_gemm(int cfg, int M, int N, int K, const void* x, int lda, const void* w, const EpiArgs* e,
                        void* stream) {
    if (M <= 0 || K % 8 || lda % 8 || lda < K || !al16(x) || !al16(w) || !epi_ok(*e, N)) return 1;
    return run_gemm(cfg, M, N, K, x, lda, w, e->bias, e->scale, *e, (cudaStream_t)stream);
}

// ---------------------------------------------------------------- small kernels
// Bicubic resize (PyTorch upsample_bicubic2d, align_corners=False, a = -0.75, replicated borders; = OpenCV INTER_CUBIC)
// of a float [B, 3, H, W] image, (v - mean[c]) / std[c], written as fp16 patch rows: out[b, gy * gw + gx, k] with
// k = (c * P + ky) * P + kx (the patch-embedding weight order), k in [3 P^2, kp) zero.
__device__ __forceinline__ float cc1(float x) { return ((1.25f * x - 2.25f) * x) * x + 1.f; }               // |x| <= 1
__device__ __forceinline__ float cc2(float x) { return ((-0.75f * x + 3.75f) * x - 6.f) * x + 3.f; }        // 1 < |x| < 2

__global__ void patches_k(const float* __restrict__ img, int B, int H, int W, int h, int w, float scy, float scx, int P,
                          int kp, float m0, float m1, float m2, float s0, float s1, float s2, __half* __restrict__ out) {
    int gw = w / P, gh = h / P;
    long long total = (long long)B * gh * gw * kp;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        int k = int(i % kp);
        long long r = i / kp;
        int pix = int(r % ((long long)gh * gw));
        int b = int(r / ((long long)gh * gw));
        if (k >= 3 * P * P) {
            out[i] = __float2half(0.f);
            continue;
        }
        int c = k / (P * P), kk = k - c * P * P, ky = kk / P, kx = kk - ky * P;
        int y = (pix / gw) * P + ky, x = (pix % gw) * P + kx;
        float ry = scy * (y + 0.5f) - 0.5f, rx = scx * (x + 0.5f) - 0.5f;
        int iy = (int)floorf(ry), ix = (int)floorf(rx);
        float ty = ry - iy, tx = rx - ix;
        float cy[4] = {cc2(ty + 1.f), cc1(ty), cc1(1.f - ty), cc2(2.f - ty)};
        float cx[4] = {cc2(tx + 1.f), cc1(tx), cc1(1.f - tx), cc2(2.f - tx)};
        int xs[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) xs[j] = min(max(ix - 1 + j, 0), W - 1);
        const float* src = img + ((long long)b * 3 + c) * H * W;
        float rows[4];
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            const float* row = src + (long long)min(max(iy - 1 + a, 0), H - 1) * W;
            rows[a] = __ldg(row + xs[0]) * cx[0] + __ldg(row + xs[1]) * cx[1] + __ldg(row + xs[2]) * cx[2] +
                      __ldg(row + xs[3]) * cx[3];
        }
        float v = rows[0] * cy[0] + rows[1] * cy[1] + rows[2] * cy[2] + rows[3] * cy[3];
        float m = c == 0 ? m0 : (c == 1 ? m1 : m2), s = c == 0 ? s0 : (c == 1 ? s1 : s2);
        out[i] = __float2half((v - m) / s);
    }
}

static dim3 grid_for(long long n) {
    long long b = (n + 255) / 256;
    return dim3((unsigned)(b < 65535 * 8 ? b : 65535 * 8));
}

// ms: mean[3], std[3]; scy / scx: input / output size (PyTorch's fp32 scale)
extern "C" int dpt_patches(const void* img, int B, int H, int W, int h, int w, float scy, float scx, int P, int kp,
                           const float* ms, void* out, void* stream) {
    if (h % P || w % P || kp < 3 * P * P || kp % 8) return 1;
    long long n = (long long)B * (h / P) * (w / P) * kp;
    patches_k<<<grid_for(n), 256, 0, (cudaStream_t)stream>>>((const float*)img, B, H, W, h, w, scy, scx, P, kp, ms[0], ms[1],
                                                             ms[2], ms[3], ms[4], ms[5], (__half*)out);
    return cudaGetLastError() == cudaSuccess ? 0 : 3;
}

// bilinear resize of a dense NHWC fp16 tensor (C % 8 == 0); src index = sc * dst (align_corners) or
// max(sc * (dst + 0.5) - 0.5, 0), scales computed by the caller as PyTorch does (fp32): upsample_bilinear2d arithmetic
// (padded: into a [N, Hd + 2, Wd + 2, C] map with a replicated border)
__global__ void bilerp_k(const __half* __restrict__ src, int N, int Hs, int Ws, __half* __restrict__ dst, int Hd, int Wd,
                         int C, float sh, float sw, int align, int padded) {
    const int CV = C / 8;
    const long long total = (long long)N * Hd * Wd * CV;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        long long pix = i / CV;
        int c0 = (int)(i - pix * CV) * 8;
        int x = (int)(pix % Wd);
        long long r = pix / Wd;
        int y = (int)(r % Hd), n = (int)(r / Hd);
        float fy = align ? sh * y : fmaxf(sh * (y + 0.5f) - 0.5f, 0.f);
        float fx = align ? sw * x : fmaxf(sw * (x + 0.5f) - 0.5f, 0.f);
        int y0 = (int)fy, x0 = (int)fx;
        int y1 = y0 + (y0 < Hs - 1), x1 = x0 + (x0 < Ws - 1);
        float ly = fy - y0, lx = fx - x0;
        float hy = 1.f - ly, hx = 1.f - lx;
        const __half* s = src + (long long)n * Hs * Ws * C + c0;
        uint4 a = __ldg(reinterpret_cast<const uint4*>(s + ((long long)y0 * Ws + x0) * C));
        uint4 b = __ldg(reinterpret_cast<const uint4*>(s + ((long long)y0 * Ws + x1) * C));
        uint4 c = __ldg(reinterpret_cast<const uint4*>(s + ((long long)y1 * Ws + x0) * C));
        uint4 d = __ldg(reinterpret_cast<const uint4*>(s + ((long long)y1 * Ws + x1) * C));
        const __half *a8 = reinterpret_cast<const __half*>(&a), *b8 = reinterpret_cast<const __half*>(&b);
        const __half *c8 = reinterpret_cast<const __half*>(&c), *d8 = reinterpret_cast<const __half*>(&d);
        uint4 o;
        __half* o8 = reinterpret_cast<__half*>(&o);
#pragma unroll
        for (int k = 0; k < 8; ++k)
            o8[k] = __float2half(hy * (hx * __half2float(a8[k]) + lx * __half2float(b8[k])) +
                                 ly * (hx * __half2float(c8[k]) + lx * __half2float(d8[k])));
        if (padded) put_padded(dst, pix, c0, C, Hd, Wd, o);
        else put8(dst + pix * C + c0, o);
    }
}

extern "C" int dpt_bilinear(const void* src, int N, int Hs, int Ws, void* dst, int Hd, int Wd, int C, float sh, float sw,
                            int align, int padded, void* stream) {
    if (C % 8 || !al16(src) || !al16(dst)) return 1;
    bilerp_k<<<grid_for((long long)N * Hd * Wd * (C / 8)), 256, 0, (cudaStream_t)stream>>>(
        (const __half*)src, N, Hs, Ws, (__half*)dst, Hd, Wd, C, sh, sw, align, padded);
    return cudaGetLastError() == cudaSuccess ? 0 : 3;
}

// DPT output tail: out[p] = relu(sum_c x[p, c] * w[c] + b) in fp32 from a dense fp16 NHWC [P, C] tensor (C % 8 == 0)
__global__ void head_dot_k(const __half* __restrict__ x, long long P, int C, const float* __restrict__ w, float b,
                           float* __restrict__ out) {
    long long p = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (p >= P) return;
    const uint4* r = reinterpret_cast<const uint4*>(x + p * C);
    float acc = b;
    for (int c8 = 0; c8 < C / 8; ++c8) {
        uint4 q = __ldg(r + c8);
        const __half* h = reinterpret_cast<const __half*>(&q);
#pragma unroll
        for (int t = 0; t < 8; ++t) acc += __half2float(h[t]) * __ldg(w + c8 * 8 + t);
    }
    out[p] = fmaxf(acc, 0.f);
}

extern "C" int dpt_head_dot(const void* x, long long P, int C, const float* w, float b, void* out, void* stream) {
    if (C % 8 || !al16(x)) return 1;
    head_dot_k<<<(unsigned)((P + 255) / 256), 256, 0, (cudaStream_t)stream>>>((const __half*)x, P, C, w, b, (float*)out);
    return cudaGetLastError() == cudaSuccess ? 0 : 3;
}
