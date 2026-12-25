#include <cuda_fp16.h>
#include <stdint.h>
#include "tensor_core.h"

// The two sigmoid gates have already been evaluated once per channel or pixel.
// Preserve half multiplication and addition rounding while writing the token
// layout required by the next projection. Both feature inputs may be strided.
extern "C" __global__ void interaction(const half* channel_features, const half* spatial_features,
        const half* channels, const half* spatial, half* out, int n, int c,
        int64_t cb, int64_t cn, int64_t cc, int64_t sb, int64_t sn, int64_t sc, int64_t count) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += int64_t(gridDim.x) * blockDim.x) {
        int ch = i % c, pixel = i / c % n;
        int64_t batch = i / c / n;
        half a = channel_features[batch*cb + pixel*cn + ch*cc];
        half b = spatial_features[batch*sb + pixel*sn + ch*sc];
        out[i] = __hadd_rn(__hmul_rn(a, channels[batch*c + ch]), __hmul_rn(b, spatial[batch*n + pixel]));
    }
}

// The same for rows of dense channels, 8-byte aligned (c, cb, cn, sb and sn multiples of 4): a thread takes 8 channels.
extern "C" __global__ void interaction8(const half* channel_features, const half* spatial_features,
        const half* channels, const half* spatial, half* out, int n, int c,
        int64_t cb, int64_t cn, int64_t sb, int64_t sn, int count) {
    const int packs = (c + 7) / 8;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += int(gridDim.x * blockDim.x)) {
        const int row = i / packs, first = 8 * (i % packs), batch = row / n, pixel = row % n;
        const half2 gate = __half2half2(spatial[row]);
        #pragma unroll
        for (int ch = first; ch < first + 8; ch += 4) {
            if (ch >= c) break;
            const uint2 a = *reinterpret_cast<const uint2*>(channel_features + batch*cb + pixel*cn + ch);
            const uint2 b = *reinterpret_cast<const uint2*>(spatial_features + batch*sb + pixel*sn + ch);
            const uint2 g = *reinterpret_cast<const uint2*>(channels + batch*c + ch);
            const half2* av = reinterpret_cast<const half2*>(&a);
            const half2* bv = reinterpret_cast<const half2*>(&b);
            const half2* gv = reinterpret_cast<const half2*>(&g);
            uint2 sum;
            half2* o = reinterpret_cast<half2*>(&sum);
            #pragma unroll
            for (int j = 0; j < 2; ++j) o[j] = __hadd2_rn(__hmul2_rn(av[j], gv[j]), __hmul2_rn(bv[j], gate));
            *reinterpret_cast<uint2*>(out + int64_t(row)*c + ch) = sum;
        }
    }
}

// DAT's rectangle-window self-attention of one window and head per block, read straight from the QKV tokens and
// written straight into the image: no window, padding or roll copies. Window token (i, j) of grid window (r, c) is
// image pixel ((r hs + i + sh) mod hp, (c ws + j + sw) mod wp) (the shifted blocks attend on roll(x, -shift)).
// Scores: q k^T * scale + table[relative offset] (the float position-bias table, scaled by log2 e on load), - 100
// between tokens of different zones in the last window row / column of a shifted grid (upstream's calculate_mask),
// softmax in float, float16 PV products with float accumulation. Head size d (even) is zero-padded to D.
// Blocks run heads-fastest (blockIdx.x = window * heads + head: a window's heads share its QKV rows in L2), one warp
// per 16-query tile up to 8 warps. Q fragments come straight from global memory; shared memory holds K, V (row-major,
// PV operands by ldmatrix.trans) and the table: two 16 x 16 windows per SM. The `v` kernels load K / V 16 bytes at
// a time (d % 8 == 0, 16-byte aligned base and strides). The same products and sums as the first version (bit-equal):
// at 512 x 512, HAT's 16 x 16 windows 3.49 -> 1.59 ms, SwinIR's 8 x 8 1.64 -> 1.04 ms, DAT's 8 x 32 1.86 -> 0.96 ms
// (RTX 5060 Ti, results/2026-12-21_winattn_kernel.md). A launch covers window rows r0 .. r0 + ghb - 1 of the gh-row
// grid; `qkv` / `out` then hold image rows row0, row0 + 1, ... (mod hp): the whole image, or one band of window rows
// (bounded QKV memory for large images, results/2026-12-21_large_token.md).
// Requirements (checked by the caller): N = hs * ws a multiple of 64 and at most 256, ws a multiple of 8.
//
// OVER: HAT's overlapping cross-attention. The keys and values of a query window are the larger kh x kw window around
// it (margins (kh - hs) / 2, (kw - ws) / 2), zero outside the image: upstream's zero-padded nn.Unfold, whose zero keys
// take part in the softmax with their position bias. No roll. `qkv` holds hk image rows, `out` starts at its row
// `first` (a stripe of a large image with its neighbor rows; first 0 and hk the height: the whole image).
//
// COS (with VEC): Swin V2's cosine attention: q and k over their L2 norms, q also times `cosine[head]`, rounded to fp16.

namespace {

constexpr int kThreads = 256;
constexpr int kChunk = 64;  // keys per online-softmax step
constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ uint32_t pack(float lo, float hi) {
    half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
}

// The factor that normalises the 8 `OCT` values of a row held 8 per lane by lanes 0 .. OCT - 1 of each group of OCT.
template <int OCT>
__device__ __forceinline__ float inverse_norm(const uint4& v) {
    const half* h = reinterpret_cast<const half*>(&v);
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += __half2float(h[e]) * __half2float(h[e]);
#pragma unroll
    for (int o = 1; o < OCT; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    return 1.f / fmaxf(sqrtf(ss), 1e-12f);
}

__device__ __forceinline__ uint32_t times(uint32_t h, float s) {
    const float2 v = __half22float2(*reinterpret_cast<const half2*>(&h));
    return pack(v.x * s, v.y * s);
}

__device__ __forceinline__ float fast_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// The buffer row of rolled image row `v` (window row * hs + token row): `qkv` / `out` hold image rows `row0`,
// `row0 + 1`, ... (mod hp), the whole image (row0 0) or one band of window rows.
__device__ __forceinline__ int buffer_row(int v, int sh, int hp, int row0) {
    const int y = (v + sh) % hp - row0;
    return y < 0 ? y + hp : y;
}

template <int D, bool VEC, bool OVER, bool COS>
__device__ void win_attn(const half* __restrict__ qkv, half* __restrict__ out, const float* __restrict__ table,
        int64_t st, int64_t sb, int64_t sy, int64_t sx, int64_t ob, int64_t oy, int64_t ox,
        int d, int hs, int ws, int hp, int wp, int gh, int gw, int sh, int sw, float scale, int heads,
        int r0, int ghb, int row0, int kh, int kw, int hk, int first, const half* __restrict__ cosine) {
    constexpr int QS = D + 8;
    extern __shared__ __align__(16) unsigned char smem[];
    const int n = hs * ws, nk = kh * kw, tw = ws + kw - 1, tn = (hs + kh - 1) * tw;
    const int threads = blockDim.x;
    half* ks = reinterpret_cast<half*>(smem);
    half* vs = ks + nk * QS;  // V, row-major like K
    float* tab = reinterpret_cast<float*>(vs + nk * QS);
    float* qs = tab + tn;  // COS: the factor of each query

    const int head = blockIdx.x % heads, win = blockIdx.x / heads;
    const int c = win % gw, r = r0 + win / gw % ghb, b = win / (gw * ghb);  // window rows r0 .. r0 + ghb - 1
    const half* base = qkv + b * sb + first * sy + head * d;
    half* obase = out + b * ob + head * d;
    for (int i = threadIdx.x; i < tn; i += threads) tab[i] = table[head * tn + i] * kLog2e;
    if (VEC) {  // 16-byte loads: d % 8 == 0, strides and base 16-byte aligned (checked by the caller)
        constexpr int oct = D / 8;
        for (int i = threadIdx.x; i < nk * oct; i += threads) {
            const int t = i / oct, k8 = 8 * (i % oct);
            int y, x;
            bool inside = true;
            if constexpr (OVER) {
                y = r * hs + t / kw - (kh - hs) / 2, x = c * ws + t % kw - (kw - ws) / 2;
                inside = y >= -first && y < hk - first && x >= 0 && x < wp;
            } else {
                y = buffer_row(r * hs + t / ws, sh, hp, row0), x = (c * ws + t % ws + sw) % wp;
            }
            uint4 k = make_uint4(0, 0, 0, 0), v = k, q = k;
            if (inside && k8 < d) {
                const half* p = base + y * sy + x * sx + k8;
                k = *reinterpret_cast<const uint4*>(p + st);
                v = *reinterpret_cast<const uint4*>(p + 2 * st);
                if constexpr (COS) q = *reinterpret_cast<const uint4*>(p);
            }
            if constexpr (COS) {
                const float ik = inverse_norm<oct>(k), iq = inverse_norm<oct>(q);
                k = make_uint4(times(k.x, ik), times(k.y, ik), times(k.z, ik), times(k.w, ik));
                if (k8 == 0) qs[t] = iq * __half2float(cosine[head]);
            }
            *reinterpret_cast<uint4*>(ks + t * QS + k8) = k;
            *reinterpret_cast<uint4*>(vs + t * QS + k8) = v;
        }
    } else {
        const int pairs = D / 2;
        for (int i = threadIdx.x; i < n * pairs; i += threads) {
            const int t = i / pairs, k2 = 2 * (i % pairs);
            const int y = buffer_row(r * hs + t / ws, sh, hp, row0), x = (c * ws + t % ws + sw) % wp;
            half2 k = __float2half2_rn(0.f), v = k;
            if (k2 < d) {
                const half* p = base + y * sy + x * sx + k2;
                k = *reinterpret_cast<const half2*>(p + st);
                v = *reinterpret_cast<const half2*>(p + 2 * st);
            }
            *reinterpret_cast<half2*>(ks + t * QS + k2) = k;
            *reinterpret_cast<half2*>(vs + t * QS + k2) = v;
        }
    }
    __syncthreads();

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t4 = lane & 3;
    const bool last_row = r == gh - 1 && sh > 0, last_col = c == gw - 1 && sw > 0;
    const float qscale = scale * kLog2e;
    for (int tile = warp; tile < n / 16; tile += threads / 32) {
        const int q0 = tile * 16 + g, q1 = q0 + 8;
        const int qi0 = q0 / ws, qj0 = q0 % ws, qi1 = q1 / ws, qj1 = q1 % ws;
        const int y0 = buffer_row(r * hs + qi0, sh, hp, row0), x0 = (c * ws + qj0 + sw) % wp;
        const int y1 = buffer_row(r * hs + qi1, sh, hp, row0), x1 = (c * ws + qj1 + sw) % wp;
        const half* p0 = base + y0 * sy + x0 * sx;
        const half* p1 = base + y1 * sy + x1 * sx;
        uint32_t a[D / 16][4];
#pragma unroll
        for (int s = 0; s < D / 16; ++s) {
            const int lo = s * 16 + 2 * t4, hi = lo + 8;
            a[s][0] = lo < d ? *reinterpret_cast<const uint32_t*>(p0 + lo) : 0u;
            a[s][1] = lo < d ? *reinterpret_cast<const uint32_t*>(p1 + lo) : 0u;
            a[s][2] = hi < d ? *reinterpret_cast<const uint32_t*>(p0 + hi) : 0u;
            a[s][3] = hi < d ? *reinterpret_cast<const uint32_t*>(p1 + hi) : 0u;
            if constexpr (COS) {
                a[s][0] = times(a[s][0], qs[q0]), a[s][1] = times(a[s][1], qs[q1]);
                a[s][2] = times(a[s][2], qs[q0]), a[s][3] = times(a[s][3], qs[q1]);
            }
        }
        // table index = qbase - (ki * tw + kj)
        const int qb0 = (qi0 + kh - 1) * tw + qj0 + kw - 1, qb1 = (qi1 + kh - 1) * tw + qj1 + kw - 1;
        const int zr0 = last_row && qi0 >= hs - sh ? 2 : 0, zr1 = last_row && qi1 >= hs - sh ? 2 : 0;
        const int zc0 = last_col && qj0 >= ws - sw ? 1 : 0, zc1 = last_col && qj1 >= ws - sw ? 1 : 0;
        const int z0 = zr0 + zc0, z1 = zr1 + zc1;
        float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
        float o[D / 8][4];
#pragma unroll
        for (int j = 0; j < D / 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;

        for (int k0 = 0; k0 < nk; k0 += kChunk) {
            float s[kChunk / 8][4];
#pragma unroll
            for (int j = 0; j < kChunk / 8; ++j) {
                s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
                const half* kr = ks + (k0 + j * 8 + g) * QS + 2 * t4;
#pragma unroll
                for (int st16 = 0; st16 < D / 16; ++st16) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(kr + st16 * 16);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(kr + st16 * 16 + 8);
                    mma16816(s[j], a[st16], b0, b1);
                }
            }
            float cm0 = -1e30f, cm1 = -1e30f;
#pragma unroll
            for (int j = 0; j < kChunk / 8; ++j) {
                const int key = k0 + j * 8, ki = key / kw, kj = key % kw + 2 * t4;  // the 8 keys share a row
                const int koff = ki * tw + kj;
                const int zk_row = last_row && ki >= hs - sh ? 2 : 0;
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int zk = zk_row + (last_col && kj + e >= ws - sw ? 1 : 0);
                    float v0 = s[j][e] * qscale + tab[qb0 - koff - e];
                    float v1 = s[j][2 + e] * qscale + tab[qb1 - koff - e];
                    if (!OVER && zk != z0) v0 -= 100.f * kLog2e;
                    if (!OVER && zk != z1) v1 -= 100.f * kLog2e;
                    s[j][e] = v0;
                    s[j][2 + e] = v1;
                    cm0 = fmaxf(cm0, v0);
                    cm1 = fmaxf(cm1, v1);
                }
            }
#pragma unroll
            for (int off = 1; off < 4; off <<= 1) {
                cm0 = fmaxf(cm0, __shfl_xor_sync(0xffffffffu, cm0, off));
                cm1 = fmaxf(cm1, __shfl_xor_sync(0xffffffffu, cm1, off));
            }
            const float n0 = fmaxf(m0, cm0), n1 = fmaxf(m1, cm1);
            const float al0 = fast_exp2(m0 - n0), al1 = fast_exp2(m1 - n1);
            m0 = n0;
            m1 = n1;
            l0 *= al0;
            l1 *= al1;
#pragma unroll
            for (int j = 0; j < D / 8; ++j) {
                o[j][0] *= al0;
                o[j][1] *= al0;
                o[j][2] *= al1;
                o[j][3] *= al1;
            }
            uint32_t p[kChunk / 16][4];
#pragma unroll
            for (int j = 0; j < kChunk / 8; ++j) {
                const float e0 = fast_exp2(s[j][0] - n0), e1 = fast_exp2(s[j][1] - n0);
                const float e2 = fast_exp2(s[j][2] - n1), e3 = fast_exp2(s[j][3] - n1);
                l0 += e0 + e1;
                l1 += e2 + e3;
                p[j / 2][(j & 1) * 2] = pack(e0, e1);
                p[j / 2][(j & 1) * 2 + 1] = pack(e2, e3);
            }
#pragma unroll
            for (int kk = 0; kk < kChunk / 16; ++kk) {
#pragma unroll
                for (int j = 0; j < D / 8; j += 2) {
                    // four 8 x 8 matrices: keys +0..7 / +8..15 x channel blocks j, j + 1; lane l addresses row
                    // l % 8 of matrix l / 8
                    const int mtx = lane >> 3, row = lane & 7;
                    const half* vr = vs + (k0 + kk * 16 + (mtx & 1) * 8 + row) * QS + (j + (mtx >> 1)) * 8;
                    uint32_t b0, b1, b2, b3;
                    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(vr));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
                    mma16816(o[j], p[kk], b0, b1);
                    mma16816(o[j + 1], p[kk], b2, b3);
                }
            }
        }
#pragma unroll
        for (int off = 1; off < 4; off <<= 1) {
            l0 += __shfl_xor_sync(0xffffffffu, l0, off);
            l1 += __shfl_xor_sync(0xffffffffu, l1, off);
        }
        const float r0 = 1.f / l0, r1 = 1.f / l1;
        half* out0 = obase + y0 * oy + x0 * ox;
        half* out1 = obase + y1 * oy + x1 * ox;
#pragma unroll
        for (int j = 0; j < D / 8; ++j) {
            const int col = j * 8 + 2 * t4;
            if (col < d) {
                *reinterpret_cast<half2*>(out0 + col) = __floats2half2_rn(o[j][0] * r0, o[j][1] * r0);
                *reinterpret_cast<half2*>(out1 + col) = __floats2half2_rn(o[j][2] * r1, o[j][3] * r1);
            }
        }
    }
}

}  // namespace

#define WIN_ATTN(NAME, D, VEC)                                                                                        \
    extern "C" __global__ void __launch_bounds__(kThreads, 2) NAME(const half* qkv, half* out, const float* table,  \
            int64_t st, int64_t sb, int64_t sy, int64_t sx, int64_t ob, int64_t oy, int64_t ox, int d, int hs, int ws, \
            int hp, int wp, int gh, int gw, int sh, int sw, float scale, int heads, int r0, int ghb, int row0) {      \
        win_attn<D, VEC, false, false>(qkv, out, table, st, sb, sy, sx, ob, oy, ox, d, hs, ws, hp, wp, gh, gw, sh, sw, \
                                       scale, heads, r0, ghb, row0, hs, ws, 0, 0, nullptr);                           \
    }
WIN_ATTN(win_heads16, 16, false)
WIN_ATTN(win_heads32, 32, false)
WIN_ATTN(win_heads16v, 16, true)
WIN_ATTN(win_heads32v, 32, true)

#define COS_ATTN(NAME, D)                                                                                             \
    extern "C" __global__ void __launch_bounds__(kThreads, 2) NAME(const half* qkv, half* out, const float* table,  \
            int64_t st, int64_t sb, int64_t sy, int64_t sx, int64_t ob, int64_t oy, int64_t ox, int d, int hs, int ws, \
            int hp, int wp, int gh, int gw, int sh, int sw, float scale, int heads, int r0, int ghb, int row0,        \
            const half* cosine) {                                                                                     \
        win_attn<D, true, false, true>(qkv, out, table, st, sb, sy, sx, ob, oy, ox, d, hs, ws, hp, wp, gh, gw, sh, sw, \
                                       scale, heads, r0, ghb, row0, hs, ws, 0, 0, cosine);                            \
    }
COS_ATTN(cos_heads16v, 16)
COS_ATTN(cos_heads32v, 32)

// Keys and values in 16-byte loads only (d % 8 == 0, aligned base and strides); one block per SM (98 KB of K, V, table)
extern "C" __global__ void __launch_bounds__(512, 1) overlap_heads32v(const half* qkv, half* out, const float* table,
        int64_t st, int64_t sb, int64_t sy, int64_t sx, int64_t ob, int64_t oy, int64_t ox, int d, int ws, int ow,
        int h, int wp, int hk, int first, float scale, int heads) {
    win_attn<32, true, true, false>(qkv, out, table, st, sb, sy, sx, ob, oy, ox, d, ws, ws, h, wp, h / ws, wp / ws, 0, 0, scale,
                                    heads, 0, h / ws, 0, ow, ow, hk, first, nullptr);
}

// nn.PixelShuffle(S) of an NHWC map: x [rows, w, c S^2] (channel o, subpixel (a, b) at o S^2 + a S + b; rows of every
// image stacked) -> y [S rows, S w, c] NHWC. A thread moves eight output channels of one input pixel, S^2 16-byte loads
// and stores (c % 8 == 0, 16-byte aligned).
template <int S>
__device__ __forceinline__ void shuffle(const uint4* x, uint4* y, int w, int c, int64_t count) {
    constexpr int S2 = S * S;
    const int packs = c / 8;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += int64_t(gridDim.x) * blockDim.x) {
        const int pack = i % packs;
        const int64_t pixel = i / packs;
        const int64_t row = pixel / w;
        const int col = pixel % w;
        uint4 in[S2];
        const half* values = reinterpret_cast<const half*>(in);
        #pragma unroll
        for (int k = 0; k < S2; ++k) in[k] = x[i * S2 + k];
        #pragma unroll
        for (int a = 0; a < S; ++a) {
            #pragma unroll
            for (int b = 0; b < S; ++b) {
                uint4 o;
                half* channels = reinterpret_cast<half*>(&o);
                #pragma unroll
                for (int j = 0; j < 8; ++j) channels[j] = values[j * S2 + a * S + b];
                y[((row * S + a) * w * S + col * S + b) * packs + pack] = o;
            }
        }
    }
}
extern "C" __global__ void shuffle2(const uint4* x, uint4* y, int w, int c, int64_t count) { shuffle<2>(x, y, w, c, count); }
extern "C" __global__ void shuffle3(const uint4* x, uint4* y, int w, int c, int64_t count) { shuffle<3>(x, y, w, c, count); }
