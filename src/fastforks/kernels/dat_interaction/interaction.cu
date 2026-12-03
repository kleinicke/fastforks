#include <cuda_fp16.h>
#include <stdint.h>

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

// DAT's rectangle-window self-attention of one window and head per block, read straight from the QKV tokens and
// written straight into the image: no window, padding or roll copies. Window token (i, j) of grid window (r, c) is
// image pixel ((r hs + i + sh) mod hp, (c ws + j + sw) mod wp) (the shifted blocks attend on roll(x, -shift)).
// Scores: q k^T * scale + table[relative offset] (the float position-bias table, scaled by log2 e on load), - 100
// between tokens of different zones in the last window row / column of a shifted grid (upstream's calculate_mask),
// softmax in float, float16 PV products with float accumulation. Head size d (even) is zero-padded to D in shared memory.
// Requirements (checked by the caller): N = hs * ws a multiple of 64 and at most 256, ws a multiple of 8.

namespace {

constexpr int kThreads = 256;
constexpr int kChunk = 64;  // keys per online-softmax step
constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack(float lo, float hi) {
    half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ float fast_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

template <int D>
__device__ void win_attn(const half* __restrict__ qkv, half* __restrict__ out, const float* __restrict__ table,
        int64_t st, int64_t sb, int64_t sy, int64_t sx, int64_t ob, int64_t oy, int64_t ox,
        int d, int hs, int ws, int hp, int wp, int gh, int gw, int sh, int sw, float scale) {
    constexpr int QS = D + 8;  // row stride of Q and K in halves (conflict-free fragment loads)
    extern __shared__ __align__(16) unsigned char smem[];
    const int n = hs * ws, vs = n + 8, tw = 2 * ws - 1, tn = (2 * hs - 1) * tw;
    half* qs = reinterpret_cast<half*>(smem);
    half* ks = qs + n * QS;
    half* vt = ks + n * QS;  // V transposed: [D][n + 8]
    float* tab = reinterpret_cast<float*>(vt + D * vs);

    const int head = blockIdx.y, win = blockIdx.x;
    const int c = win % gw, r = win / gw % gh, b = win / (gw * gh);
    const half* base = qkv + b * sb + head * d;
    half* obase = out + b * ob + head * d;
    for (int i = threadIdx.x; i < tn; i += kThreads) tab[i] = table[head * tn + i] * kLog2e;
    const int pairs = D / 2;
    for (int i = threadIdx.x; i < n * pairs; i += kThreads) {
        const int t = i / pairs, k2 = 2 * (i % pairs);
        const int y = (r * hs + t / ws + sh) % hp, x = (c * ws + t % ws + sw) % wp;
        half2 q = __float2half2_rn(0.f), k = q, v = q;
        if (k2 < d) {
            const half* p = base + y * sy + x * sx + k2;
            q = *reinterpret_cast<const half2*>(p);
            k = *reinterpret_cast<const half2*>(p + st);
            v = *reinterpret_cast<const half2*>(p + 2 * st);
        }
        *reinterpret_cast<half2*>(qs + t * QS + k2) = q;
        *reinterpret_cast<half2*>(ks + t * QS + k2) = k;
        vt[k2 * vs + t] = __low2half(v);
        vt[(k2 + 1) * vs + t] = __high2half(v);
    }
    __syncthreads();

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t4 = lane & 3;
    const bool last_row = r == gh - 1 && sh > 0, last_col = c == gw - 1 && sw > 0;
    const float qscale = scale * kLog2e;
    for (int tile = warp; tile < n / 16; tile += kThreads / 32) {
        const int q0 = tile * 16 + g, q1 = q0 + 8;
        uint32_t a[D / 16][4];
#pragma unroll
        for (int s = 0; s < D / 16; ++s) {
            a[s][0] = *reinterpret_cast<const uint32_t*>(qs + q0 * QS + s * 16 + 2 * t4);
            a[s][1] = *reinterpret_cast<const uint32_t*>(qs + q1 * QS + s * 16 + 2 * t4);
            a[s][2] = *reinterpret_cast<const uint32_t*>(qs + q0 * QS + s * 16 + 8 + 2 * t4);
            a[s][3] = *reinterpret_cast<const uint32_t*>(qs + q1 * QS + s * 16 + 8 + 2 * t4);
        }
        const int qi0 = q0 / ws, qj0 = q0 % ws, qi1 = q1 / ws, qj1 = q1 % ws;
        // table index = qbase - (ki * tw + kj)
        const int qb0 = (qi0 + hs - 1) * tw + qj0 + ws - 1, qb1 = (qi1 + hs - 1) * tw + qj1 + ws - 1;
        const int zr0 = last_row && qi0 >= hs - sh ? 2 : 0, zr1 = last_row && qi1 >= hs - sh ? 2 : 0;
        const int zc0 = last_col && qj0 >= ws - sw ? 1 : 0, zc1 = last_col && qj1 >= ws - sw ? 1 : 0;
        const int z0 = zr0 + zc0, z1 = zr1 + zc1;
        float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
        float o[D / 8][4];
#pragma unroll
        for (int j = 0; j < D / 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;

        for (int k0 = 0; k0 < n; k0 += kChunk) {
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
                const int key = k0 + j * 8, ki = key / ws, kj = key % ws + 2 * t4;  // the 8 keys share a row
                const int koff = ki * tw + kj;
                const int zk_row = last_row && ki >= hs - sh ? 2 : 0;
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int zk = zk_row + (last_col && kj + e >= ws - sw ? 1 : 0);
                    float v0 = s[j][e] * qscale + tab[qb0 - koff - e];
                    float v1 = s[j][2 + e] * qscale + tab[qb1 - koff - e];
                    if (zk != z0) v0 -= 100.f * kLog2e;
                    if (zk != z1) v1 -= 100.f * kLog2e;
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
                for (int j = 0; j < D / 8; ++j) {
                    const half* vr = vt + (j * 8 + g) * vs + k0 + kk * 16 + 2 * t4;
                    mma16816(o[j], p[kk], *reinterpret_cast<const uint32_t*>(vr),
                             *reinterpret_cast<const uint32_t*>(vr + 8));
                }
            }
        }
#pragma unroll
        for (int off = 1; off < 4; off <<= 1) {
            l0 += __shfl_xor_sync(0xffffffffu, l0, off);
            l1 += __shfl_xor_sync(0xffffffffu, l1, off);
        }
        const float r0 = 1.f / l0, r1 = 1.f / l1;
        const int y0 = (r * hs + qi0 + sh) % hp, x0 = (c * ws + qj0 + sw) % wp;
        const int y1 = (r * hs + qi1 + sh) % hp, x1 = (c * ws + qj1 + sw) % wp;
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

#define WIN_ATTN(D)                                                                                                   \
    extern "C" __global__ void __launch_bounds__(kThreads) win_attn##D(const half* qkv, half* out,                    \
            const float* table, int64_t st, int64_t sb, int64_t sy, int64_t sx, int64_t ob, int64_t oy, int64_t ox,  \
            int d, int hs, int ws, int hp, int wp, int gh, int gw, int sh, int sw, float scale) {             \
        win_attn<D>(qkv, out, table, st, sb, sy, sx, ob, oy, ox, d, hs, ws, hp, wp, gh, gw, sh, sw, scale);     \
    }
WIN_ATTN(16)
WIN_ATTN(32)
