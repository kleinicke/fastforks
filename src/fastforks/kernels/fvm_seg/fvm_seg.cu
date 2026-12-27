// fvm_seg: the Mask2Former / OneFormer kernels of fast-vision-models (exp 009 seg_kernels.cu, Apache-2.0): fused
// multi-scale deformable self-attention of the pixel decoder, and the Swin layer gathers (LayerNorm + pad + roll +
// window partition; window reverse + roll back + crop + residual + layernorm_after). fp16, nothing depends on the
// input size.
#include <cuda_fp16.h>
#include <stdint.h>

// value: fp16 [B, S, NH, D] (D a multiple of 8, 16-byte aligned);
// off: fp16 [B, S, NH, L, P, 2] raw offsets (pixels of the target level);
// logit: fp16 [B, S, NH, L*P] pre-softmax weights; shapes: int32 [L, 2] (h, w); start: int32 [L] level start index.
// out: fp16 [B, S, NH, D]. Softmax, locations and bilinear weights in fp32; grid_sample semantics (align_corners=False,
// zero padding): x = loc_x * w - 0.5. One thread per (b, s, h, d/8).
extern "C" __global__ void msda_self_h(const __half* __restrict__ value, const __half* __restrict__ off,
                                       const __half* __restrict__ logit, const int* __restrict__ shapes,
                                       const int* __restrict__ start, __half* __restrict__ out,
                                       int B, int S, int NH, int D, int L, int P) {
    int D8 = D / 8;
    long long n = (long long)B * S * NH * D8;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        int d8 = (int)(i % D8);
        long long t = i / D8;
        int h = (int)(t % NH);
        t /= NH;
        int s = (int)(t % S);
        int b = (int)(t / S);
        // reference point of query s
        int lq = 0;
        for (int l = 1; l < L; ++l) if (s >= start[l]) lq = l;
        int qi = s - start[lq], qw = shapes[2 * lq + 1], qh = shapes[2 * lq];
        float rx = ((qi % qw) + 0.5f) / qw, ry = ((qi / qw) + 0.5f) / qh;
        long long qbase = ((long long)b * S + s) * NH + h;
        const __half* lg = logit + qbase * L * P;
        const __half* of = off + qbase * L * P * 2;
        float mx = -INFINITY;
        for (int k = 0; k < L * P; ++k) mx = fmaxf(mx, __half2float(lg[k]));
        float den = 0.f;
        for (int k = 0; k < L * P; ++k) den += __expf(__half2float(lg[k]) - mx);
        float inv = 1.f / den;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int l = 0; l < L; ++l) {
            int hl = shapes[2 * l], wl = shapes[2 * l + 1];
            const uint4* vb = (const uint4*)(value + (((long long)b * S + start[l]) * NH + h) * D) + d8;
            long long rowp = (long long)wl * NH * D8;   // uint4 stride of one row of this level
            long long colp = (long long)NH * D8;
            for (int p = 0; p < P; ++p) {
                int k = l * P + p;
                float a = __expf(__half2float(lg[k]) - mx) * inv;
                float x = (rx + __half2float(of[2 * k]) / wl) * wl - 0.5f;
                float y = (ry + __half2float(of[2 * k + 1]) / hl) * hl - 0.5f;
                int x0 = (int)floorf(x), y0 = (int)floorf(y);
                float lx = x - x0, ly = y - y0;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    int xx = x0 + (c & 1), yy = y0 + (c >> 1);
                    if (xx < 0 || yy < 0 || xx >= wl || yy >= hl) continue;
                    float wgt = a * ((c & 1) ? lx : 1.f - lx) * ((c >> 1) ? ly : 1.f - ly);
                    const uint4 u = vb[yy * rowp + xx * colp];
                    const __half2* v2 = (const __half2*)&u;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 v = __half22float2(v2[j]);
                        acc[2 * j] += wgt * v.x;
                        acc[2 * j + 1] += wgt * v.y;
                    }
                }
            }
        }
        uint4 o;
        #pragma unroll
        for (int j = 0; j < 4; ++j) ((__half2*)&o)[j] = __floats2half2_rn(acc[2 * j], acc[2 * j + 1]);
        ((uint4*)(out + qbase * D))[d8] = o;
    }
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ void ln_row(const __half2* __restrict__ xr, const __half2* __restrict__ w2,
                                       const __half2* __restrict__ b2, __half2* __restrict__ o, int C, float eps, int lane) {
    int C2 = C / 2;
    float s = 0.f;
    for (int c = lane; c < C2; c += 32) { float2 v = __half22float2(xr[c]); s += v.x + v.y; }
    float mean = warp_sum(s) / C;
    float q = 0.f;
    for (int c = lane; c < C2; c += 32) { float2 v = __half22float2(xr[c]); v.x -= mean; v.y -= mean; q += v.x * v.x + v.y * v.y; }
    float rstd = rsqrtf(warp_sum(q) / C + eps);
    for (int c = lane; c < C2; c += 32) {
        float2 v = __half22float2(xr[c]), ww = __half22float2(w2[c]), bb = __half22float2(b2[c]);
        o[c] = __floats2half2_rn((v.x - mean) * rstd * ww.x + bb.x, (v.y - mean) * rstd * ww.y + bb.y);
    }
}

// out[r] = idx[r] >= 0 ? LayerNorm(x[idx[r]]) : 0    (Swin: LN + pad + roll + window partition in one pass)
extern "C" __global__ void ln_gather_h(const __half* __restrict__ x, const int* __restrict__ idx, const __half* __restrict__ w,
                                       const __half* __restrict__ b, __half* __restrict__ out, int R, int C, float eps) {
    int lane = threadIdx.x & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    for (int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; r < R; r += nw) {
        int s = idx[r];
        __half2* o = (__half2*)(out + (long long)r * C);
        if (s < 0) {
            for (int c = lane; c < C / 2; c += 32) o[c] = __float2half2_rn(0.f);
            continue;
        }
        ln_row((const __half2*)(x + (long long)s * C), (const __half2*)w, (const __half2*)b, o, C, eps, lane);
    }
}

// h[t] = res[t] + o[inv[t]] (rounded to fp16 like the eager add), y[t] = LayerNorm(h[t])
// (Swin: window reverse + roll back + crop + residual + layernorm_after in one pass)
extern "C" __global__ void gather_add_ln_h(const __half* __restrict__ o, const int* __restrict__ inv, const __half* __restrict__ res,
                                           const __half* __restrict__ w, const __half* __restrict__ b, __half* __restrict__ h,
                                           __half* __restrict__ y, int N, int C, float eps) {
    int lane = threadIdx.x & 31;
    int nw = (gridDim.x * blockDim.x) >> 5;
    int C2 = C / 2;
    for (int t = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; t < N; t += nw) {
        const __half2* src = (const __half2*)(o + (long long)inv[t] * C);
        const __half2* rr = (const __half2*)(res + (long long)t * C);
        __half2* hr = (__half2*)(h + (long long)t * C);
        for (int c = lane; c < C2; c += 32) hr[c] = __hadd2(rr[c], src[c]);
        __syncwarp();
        ln_row(hr, (const __half2*)w, (const __half2*)b, (__half2*)(y + (long long)t * C), C, eps, lane);
    }
}

// ConvNeXt stem in one pass: LayerNorm(K)(Conv2d(3, K, 4, stride 4)(x) + cb) of an NCHW float32 image [B, 3, H, W] ->
// NHWC fp16 [B, H/4, W/4, K] (floor), fp32 sums and statistics: neither the image nor the conv output is rounded to
// fp16 before the LayerNorm, which amplifies that rounding. wt: fp16 [48, K] in (ky, kx, c) order; cb, lw, lb: fp16 [K]
// conv bias, LayerNorm weight and bias. Block = 8 warps, grid-stride over strips of 8 output pixels of one row: a warp
// loads the strip's 3 x 4 x 32 input floats coalesced into shared memory, then computes 4 pixels at a time, lane l
// holding the channel pairs l + 32 j (j < NJ = ceil(K / 64); the weights in shared memory are zero-padded to NJ * 32
// pairs). K even, <= 256.
template <int NJ>
__device__ __forceinline__ void stem_ln_warp(const float* __restrict__ x, const __half2* __restrict__ sw,
                                             float* __restrict__ sx, const __half* __restrict__ cb,
                                             const __half* __restrict__ lw, const __half* __restrict__ lb,
                                             __half* __restrict__ y, int B, int H, int W, int K, float eps, int lane,
                                             long long gw, long long nw) {
    const int Ho = H >> 2, Wo = W >> 2, SW = (Wo + 7) >> 3, K2 = K >> 1;
    const long long S = (long long)B * Ho * SW;
    float2 cbv[NJ], lwv[NJ], lbv[NJ];
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        int q = lane + 32 * j;
        bool ok = q < K2;
        cbv[j] = ok ? __half22float2(((const __half2*)cb)[q]) : make_float2(0.f, 0.f);
        lwv[j] = ok ? __half22float2(((const __half2*)lw)[q]) : make_float2(0.f, 0.f);
        lbv[j] = ok ? __half22float2(((const __half2*)lb)[q]) : make_float2(0.f, 0.f);
    }
    const float inv_k = 1.f / K;
    for (long long s = gw; s < S; s += nw) {
        const int ox0 = (int)(s % SW) * 8;
        const long long r = s / SW;
        const int oy = (int)(r % Ho), b = (int)(r / Ho);
        const int ix = ox0 * 4 + lane;
        __syncwarp();  // the previous strip's reads of sx are done
#pragma unroll
        for (int c = 0; c < 3; ++c)
#pragma unroll
            for (int ky = 0; ky < 4; ++ky) {
                float v = 0.f;
                if (ix < Wo * 4) v = __ldg(x + (((long long)b * 3 + c) * H + oy * 4 + ky) * W + ix);
                sx[(lane >> 2) * 48 + (ky * 4 + (lane & 3)) * 3 + c] = v;
            }
        __syncwarp();
#pragma unroll 1
        for (int g = 0; g < 2; ++g) {
            float2 acc[4][NJ];
#pragma unroll
            for (int p = 0; p < 4; ++p)
#pragma unroll
                for (int j = 0; j < NJ; ++j) acc[p][j] = cbv[j];
#pragma unroll 2
            for (int k4 = 0; k4 < 48 / 4; ++k4) {
                float4 v[4];
#pragma unroll
                for (int p = 0; p < 4; ++p) v[p] = reinterpret_cast<const float4*>(sx + (g * 4 + p) * 48)[k4];
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
                    for (int j = 0; j < NJ; ++j) {
                        float2 ww = __half22float2(sw[(k4 * 4 + kk) * (NJ * 32) + lane + 32 * j]);
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            float vv = kk == 0 ? v[p].x : kk == 1 ? v[p].y : kk == 2 ? v[p].z : v[p].w;
                            acc[p][j].x += vv * ww.x;
                            acc[p][j].y += vv * ww.y;
                        }
                    }
                }
            }
            float mean[4], rstd[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {  // padded pairs are exactly 0 (zero weights and bias)
                float s1 = 0.f;
#pragma unroll
                for (int j = 0; j < NJ; ++j) s1 += acc[p][j].x + acc[p][j].y;
                mean[p] = warp_sum(s1) * inv_k;
            }
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                float s2 = 0.f;
#pragma unroll
                for (int j = 0; j < NJ; ++j)
                    if (lane + 32 * j < K2) {
                        float dx = acc[p][j].x - mean[p], dy = acc[p][j].y - mean[p];
                        s2 += dx * dx + dy * dy;
                    }
                rstd[p] = rsqrtf(warp_sum(s2) * inv_k + eps);
            }
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int ox = ox0 + g * 4 + p;
                if (ox >= Wo) break;
                __half2* o = (__half2*)(y + (((long long)b * Ho + oy) * Wo + ox) * K);
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    int q = lane + 32 * j;
                    if (q < K2)
                        o[q] = __floats2half2_rn((acc[p][j].x - mean[p]) * rstd[p] * lwv[j].x + lbv[j].x,
                                                 (acc[p][j].y - mean[p]) * rstd[p] * lwv[j].y + lbv[j].y);
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) stem_ln_h(const float* __restrict__ x, const __half* __restrict__ wt,
                                                            const __half* __restrict__ cb, const __half* __restrict__ lw,
                                                            const __half* __restrict__ lb, __half* __restrict__ y, int B,
                                                            int H, int W, int K, float eps) {
    __shared__ __align__(16) __half2 sw[48 * 128];
    __shared__ __align__(16) float sx[8][8][48];
    const int nj = (K + 63) >> 6, K2 = K >> 1, row = nj * 32;
    for (int t = threadIdx.x; t < 48 * row; t += blockDim.x) {
        int k = t / row, q = t - k * row;
        sw[t] = q < K2 ? ((const __half2*)wt)[k * K2 + q] : __float2half2_rn(0.f);
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    const long long gw = (long long)blockIdx.x * 8 + wi, nw = (long long)gridDim.x * 8;
    switch (nj) {
        case 1: stem_ln_warp<1>(x, sw, sx[wi][0], cb, lw, lb, y, B, H, W, K, eps, lane, gw, nw); break;
        case 2: stem_ln_warp<2>(x, sw, sx[wi][0], cb, lw, lb, y, B, H, W, K, eps, lane, gw, nw); break;
        case 3: stem_ln_warp<3>(x, sw, sx[wi][0], cb, lw, lb, y, B, H, W, K, eps, lane, gw, nw); break;
        default: stem_ln_warp<4>(x, sw, sx[wi][0], cb, lw, lb, y, B, H, W, K, eps, lane, gw, nw); break;
    }
}
