// Grounding DINO's encoder layer. Image <-> text attention from one matrix of float16 logits s [image tokens, columns], the
// columns of all heads (text tokens, padded to a multiple of 8, at most 256 a head) side by side: `stats` finds the logarithms
// of the sums of exp(s) over each head's columns and over the image tokens, `to_image` and `to_text` multiply exp(s - log sum)
// with the values without storing it. Then the image tokens' multi-scale deformable attention, `deform`.
#include <cuda_fp16.h>
#include <stdint.h>
#include "tensor_core.h"

#define DEVICE __device__ __forceinline__
using Hf = __half;
using Hf2 = __half2;

constexpr float LOG2E = 1.4426950408889634f;
constexpr int D = 256;  // channels of the tokens

DEVICE uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVICE void ldsm(uint32_t at, uint32_t (&r)[4]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
}
DEVICE void ldsm_t(uint32_t at, uint32_t (&r)[4]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
}
DEVICE float exp2_(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
DEVICE float2 unpack2(uint32_t v) { return __half22float2(*reinterpret_cast<const Hf2*>(&v)); }
DEVICE uint32_t pack2(float lo, float hi) {
    const Hf2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}
DEVICE void unpack8(uint4 c, float (&v)[8]) {
    const uint32_t w[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = unpack2(w[j]);
        v[2 * j] = f.x, v[2 * j + 1] = f.y;
    }
}

// All logarithms are to base 2. One block per `chunk` rows and head: rows_log [heads, rows]; the largest value of each column in a
// warp's rows and the sum of 2^(value - it): part [heads, 4 * blocks, columns of a head].
constexpr int N = 4;
extern "C" __global__ void stats(const uint4* __restrict__ s, float* __restrict__ rows_log, float2* __restrict__ part, int rows, int cols, int heads,
                                 int chunk) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, head = blockIdx.y, cells = cols / 8;
    const bool in = lane < cells;
    const uint4* from = s + head * cells + min(lane, cells - 1);
    float most[8], sum[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) most[j] = -INFINITY, sum[j] = 0.f;
    const int end = min(rows, int(blockIdx.x + 1) * chunk);
    for (int r = blockIdx.x * chunk + warp; r < end; r += 4 * N) {  // N rows at once, for the latency
        float v[N][8], top[N], all[N];
        uint4 c[N];
#pragma unroll
        for (int i = 0; i < N; ++i) c[i] = from[(int64_t)min(r + 4 * i, end - 1) * heads * cells];
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const bool ok = in && r + 4 * i < end;
            unpack8(c[i], v[i]);
            top[i] = -INFINITY, all[i] = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                v[i][j] = in ? v[i][j] * LOG2E : -INFINITY;
                top[i] = fmaxf(top[i], v[i][j]);
                const float x = ok ? v[i][j] : -1e30f, d = x - most[j], e = exp2_(-fabsf(d));  // online softmax
                sum[j] = d > 0.f ? fmaf(sum[j], e, 1.f) : sum[j] + e;
                most[j] = fmaxf(most[j], x);
            }
        }
#pragma unroll
        for (int o = 16; o; o >>= 1)
#pragma unroll
            for (int i = 0; i < N; ++i) top[i] = fmaxf(top[i], __shfl_xor_sync(0xffffffffu, top[i], o));
#pragma unroll
        for (int i = 0; i < N; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) all[i] += exp2_(v[i][j] - top[i]);
#pragma unroll
        for (int o = 16; o; o >>= 1)
#pragma unroll
            for (int i = 0; i < N; ++i) all[i] += __shfl_xor_sync(0xffffffffu, all[i], o);
#pragma unroll
        for (int i = 0; i < N; ++i)
            if (lane == 0 && r + 4 * i < end) rows_log[(int64_t)head * rows + r + 4 * i] = top[i] + log2f(all[i]);
    }
    if (in)
#pragma unroll
        for (int j = 0; j < 8; ++j)
            part[((int64_t)head * gridDim.x * 4 + blockIdx.x * 4 + warp) * cols + lane * 8 + j] = make_float2(most[j], sum[j]);
}

// The parts of a column joined: columns_log [heads, columns of a head].
extern "C" __global__ void join(const float2* __restrict__ part, float* __restrict__ columns_log, int parts, int cols, int heads) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, head = i / cols;
    if (head >= heads) return;
    part += (int64_t)head * parts * cols + i % cols;
    float most = -INFINITY, sum = 0.f;
    for (int p = 0; p < parts; ++p) {
        const float2 v = part[(int64_t)p * cols];
        const float d = v.x - most, e = v.y > 0.f ? exp2_(-fabsf(d)) : 0.f;
        sum = d > 0.f ? fmaf(sum, e, v.y) : fmaf(v.y, e, sum);
        most = fmaxf(most, v.x);
    }
    columns_log[i] = most + log2f(sum);
}

// A tile of 64 rows x 256 channels of P V by 8 warps (32 rows x 64 channels each), over 32 of the K keys at a time: V's go to
// shared memory as they are, P's through the threads, which turn logits into weights. Partial sums over 32 keys are float16, the
// others float32.
constexpr int ROWS = 64, KEYS = 32, THREADS = 256;
struct Slot {
    Hf v[KEYS * D];
    Hf p[ROWS * KEYS];  // TEXT: transposed, [KEYS, ROWS]
};
template <bool TEXT, class Weights>
DEVICE void product(Slot (&smem)[2], const Hf* v, int keys, Weights& weights, float (&acc)[2][8][4]) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, mine = warp & 1, wide = warp >> 1;
    auto values = [&](Slot& to, int k) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = t + i * THREADS, r = c / 32, cell = c % 32;
            cp16(smem_u32(to.v + r * D + (cell ^ (r & 7)) * 8), v + (int64_t)min(k + r, keys - 1) * D + cell * 8, k + r < keys);
        }
        cp_commit();
    };
#pragma unroll
    for (int i = 0; i < 64; ++i) acc[i >> 5][i >> 2 & 7][i & 3] = 0.f;
    values(smem[0], 0);
    weights.load(0);
    weights.store(smem[0].p);
    for (int k = 0, i = 0; k < keys; k += KEYS, i ^= 1) {
        cp_wait<0>();
        __syncthreads();
        const bool more = k + KEYS < keys;
        if (more) {
            values(smem[i ^ 1], k + KEYS);
            weights.load(k + KEYS);
        }
        uint32_t part[2][8][2] = {};
#pragma unroll
        for (int j = 0; j < 2; ++j) {  // 16 keys
            uint32_t a[2][4], b[4];
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int first = mine * 32 + m * 16;
                if (TEXT) {
                    const int r = j * 16 + (lane >> 4) * 8 + (lane & 7), cell = first / 8 + (lane >> 3 & 1);
                    ldsm_t(smem_u32(smem[i].p + r * ROWS + (cell ^ (r & 7)) * 8), a[m]);
                } else {
                    const int r = first + (lane & 15), cell = j * 2 + (lane >> 4);
                    ldsm(smem_u32(smem[i].p + r * KEYS + (cell ^ (r & 3)) * 8), a[m]);
                }
            }
#pragma unroll
            for (int n = 0; n < 8; n += 2) {
                const int r = j * 16 + (lane & 15), cell = wide * 8 + n + (lane >> 4);
                ldsm_t(smem_u32(smem[i].v + r * D + (cell ^ (r & 7)) * 8), b);
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    mma16816(part[m][n], a[m], b[0], b[1]);
                    mma16816(part[m][n + 1], a[m], b[2], b[3]);
                }
            }
        }
        if (more) weights.store(smem[i ^ 1].p);
#pragma unroll
        for (int n = 0; n < 32; ++n) {
            const float2 f = unpack2(part[n >> 4][n >> 1 & 7][n & 1]);
            acc[n >> 4][n >> 1 & 7][(n & 1) * 2] += f.x, acc[n >> 4][n >> 1 & 7][(n & 1) * 2 + 1] += f.y;
        }
    }
}

// The attention of an image token to the text: 8 logits of a row per thread.
struct ToText {
    const uint4* s;  // the row's first cell
    const float* log;  // the row's logarithm for the first head
    int cells, head_cells, rows, at, k;  // of all heads, of one; the image tokens
    uint4 next;
    float less;
    DEVICE void load(int key) {
        k = key / 8 + (threadIdx.x & 3);
        const int c = min(k, cells - 1);
        next = s[c], less = log[(int64_t)(c / head_cells) * rows];
    }
    DEVICE void store(Hf* to) {
        float v[8];
        unpack8(next, v);
        uint32_t w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) w[j] = k < cells ? pack2(exp2_(fmaf(v[2 * j], LOG2E, -less)), exp2_(fmaf(v[2 * j + 1], LOG2E, -less))) : 0u;
        const int r = threadIdx.x >> 2;
        *reinterpret_cast<uint4*>(to + r * KEYS + ((threadIdx.x & 3) ^ (r & 3)) * 8) = make_uint4(w[0], w[1], w[2], w[3]);
    }
};
// out [rows, 256] = x + bias + the sum over all heads and text tokens of P * values [columns, 256]; moved = out + pos
extern "C" __global__ void __launch_bounds__(THREADS, 2) to_image(const Hf* __restrict__ s, const float* __restrict__ rows_log, const Hf* __restrict__ values,
                                                                 const Hf* __restrict__ x, const Hf* __restrict__ bias, const Hf* __restrict__ pos, Hf* __restrict__ out,
                                                                 Hf* __restrict__ moved, int rows, int cols, int heads) {
    __shared__ __align__(128) Slot smem[2];
    const int first = blockIdx.x * ROWS, row = min(first + int(threadIdx.x >> 2), rows - 1), all = cols * heads;
    ToText w{reinterpret_cast<const uint4*>(s + (int64_t)row * all), rows_log + row, all / 8, cols / 8, rows};
    float acc[2][8][4];
    product<false>(smem, values, all, w, acc);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int m = i >> 4, n = i >> 1 & 7, h = i & 1, r = first + (warp & 1) * 32 + m * 16 + h * 8 + (lane >> 2), c = (warp >> 1) * 64 + n * 8 + (lane & 3) * 2;
        if (r >= rows) continue;
        const float2 a = unpack2(*reinterpret_cast<const uint32_t*>(x + (int64_t)r * D + c)), b = unpack2(*reinterpret_cast<const uint32_t*>(bias + c));
        const uint32_t y = pack2(acc[m][n][2 * h] + b.x + a.x, acc[m][n][2 * h + 1] + b.y + a.y), at = *reinterpret_cast<const uint32_t*>(pos + (int64_t)r * D + c);
        *reinterpret_cast<uint32_t*>(out + (int64_t)r * D + c) = y;
        const Hf2 z = __hadd2(*reinterpret_cast<const Hf2*>(&y), *reinterpret_cast<const Hf2*>(&at));
        *reinterpret_cast<Hf2*>(moved + (int64_t)r * D + c) = z;
    }
}

// The attention of a text token to the image, times 256, as most weights are below float16's normal numbers: 8 columns of an
// image token per thread.
struct ToImage {
    const uint4* s;  // the thread's cell of the first image token
    int64_t step;  // cells from token to token
    int keys, k;
    float less[8];
    uint4 next;
    DEVICE void load(int key) {
        k = key + (threadIdx.x >> 3);
        next = s[min(k, keys - 1) * step];
    }
    DEVICE void store(Hf* to) {
        float v[8];
        unpack8(next, v);
        uint32_t w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) w[j] = k < keys ? pack2(exp2_(fmaf(v[2 * j], LOG2E, less[2 * j])), exp2_(fmaf(v[2 * j + 1], LOG2E, less[2 * j + 1]))) : 0u;
        const int r = threadIdx.x >> 3;
        *reinterpret_cast<uint4*>(to + r * ROWS + ((threadIdx.x & 7) ^ (r & 7)) * 8) = make_uint4(w[0], w[1], w[2], w[3]);
    }
};
// means [parts, columns of all heads, 256]: the sums of P x over a part of the image tokens
extern "C" __global__ void __launch_bounds__(THREADS, 2) to_text(const Hf* __restrict__ s, const float* __restrict__ columns_log, const Hf* __restrict__ x,
                                                                float* __restrict__ means, int rows, int all, int step) {
    __shared__ __align__(128) Slot smem[2];
    const int from = blockIdx.y * step, first = blockIdx.x * ROWS, cell = min(first / 8 + int(threadIdx.x & 7), all / 8 - 1);
    ToImage w{reinterpret_cast<const uint4*>(s + (int64_t)from * all) + cell, all / 8, min(step, rows - from)};
#pragma unroll
    for (int j = 0; j < 8; ++j) w.less[j] = 8.f - columns_log[cell * 8 + j];
    float acc[2][8][4];
    product<true>(smem, x + (int64_t)from * D, w.keys, w, acc);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int m = i >> 4, n = i >> 1 & 7, h = i & 1, r = first + (warp & 1) * 32 + m * 16 + h * 8 + (lane >> 2), c = (warp >> 1) * 64 + n * 8 + (lane & 3) * 2;
        if (r < all) *reinterpret_cast<float2*>(means + ((int64_t)blockIdx.y * all + r) * D + c) = make_float2(acc[m][n][2 * h] / 256.f, acc[m][n][2 * h + 1] / 256.f);
    }
}

// Multi-scale deformable attention of the image tokens to themselves. value [tokens, heads, 32]; offsets [tokens, heads, levels, 4, 2]
// in pixels of their level from the token's own centre, logits [tokens, heads, levels, 4], with `ldo` and `ldl` values from token to
// token; out [tokens, heads, 32]. sizes: height, width and first token per level. A block has 4 x 4 tokens of a map and one
// head, so that its samples share cache lines; a thread has 8 channels of a token: fewer, wider threads wait longer.
constexpr int LEVELS = 5, POINTS = 4, SIDE = 4;
extern "C" __global__ void deform(const uint4* __restrict__ value, const Hf2* __restrict__ offsets, const Hf* __restrict__ logits, uint4* __restrict__ out,
                                  const int* __restrict__ sizes, int levels, int heads, int ldo, int ldl) {
    int b = blockIdx.x, own = 0;
    for (;; ++own) {
        const int tiles = (sizes[3 * own] + SIDE - 1) / SIDE * ((sizes[3 * own + 1] + SIDE - 1) / SIDE);
        if (b < tiles || own + 1 == levels) break;
        b -= tiles;
    }
    const int part = threadIdx.x & 3, t = threadIdx.x >> 2, head = blockIdx.y, across = (sizes[3 * own + 1] + SIDE - 1) / SIDE;
    const int y = b / across * SIDE + t / SIDE, x = b % across * SIDE + t % SIDE;
    if (y >= sizes[3 * own] || x >= sizes[3 * own + 1]) return;
    const int token = sizes[3 * own + 2] + y * sizes[3 * own + 1] + x;
    const float cy = (y + .5f) / sizes[3 * own], cx = (x + .5f) / sizes[3 * own + 1];
    const Hf2* off = offsets + (int64_t)token * (ldo / 2) + head * levels * POINTS;
    const Hf* log = logits + (int64_t)token * ldl + head * levels * POINTS;
    float w[LEVELS * POINTS], most = -INFINITY, all = 0.f;
#pragma unroll
    for (int i = 0; i < LEVELS * POINTS; ++i) most = fmaxf(most, w[i] = i < levels * POINTS ? __half2float(log[i]) : -INFINITY);
#pragma unroll
    for (int i = 0; i < LEVELS * POINTS; ++i) all += w[i] = exp2_((w[i] - most) * LOG2E);
    float sum[8] = {};
    for (int l = 0; l < levels; ++l) {
        const int h = sizes[3 * l], wide = sizes[3 * l + 1];
        const uint4* map = value + ((int64_t)sizes[3 * l + 2] * heads + head) * 4 + part;
        // the samples of a level at once, for the latency
        Hf2 f[POINTS][4];
        uint4 c[POINTS][4];
#pragma unroll
        for (int p = 0; p < POINTS; ++p) {
            const float2 o = __half22float2(off[l * POINTS + p]);
            // two pixels outside is as good as any further
            const float u = fminf(fmaxf(fmaf(cx, float(wide), o.x - .5f), -2.f), wide + 1.f), v = fminf(fmaxf(fmaf(cy, float(h), o.y - .5f), -2.f), h + 1.f);
            const float fu = floorf(u), fv = floorf(v), du = u - fu, dv = v - fv;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int yy = int(fv) + (i >> 1), xx = int(fu) + (i & 1);
                const bool in = yy >= 0 && yy < h && xx >= 0 && xx < wide;
                f[p][i] = __float2half2_rn(in ? (i & 1 ? du : 1.f - du) * (i >> 1 ? dv : 1.f - dv) : 0.f);
                const uint4* at = map + (int64_t)(in ? yy * wide + xx : 0) * heads * 4;
                c[p][i] = *at;
            }
        }
#pragma unroll
        for (int p = 0; p < POINTS; ++p)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                Hf2 x = {};
#pragma unroll
                for (int i = 0; i < 4; ++i) x = __hfma2(f[p][i], *reinterpret_cast<const Hf2*>(&c[p][i].x + j), x);
                const float2 y = __half22float2(x);
                sum[2 * j] = fmaf(w[l * POINTS + p], y.x, sum[2 * j]), sum[2 * j + 1] = fmaf(w[l * POINTS + p], y.y, sum[2 * j + 1]);
            }
    }
    out += ((int64_t)token * heads + head) * 4 + part;
    *out = make_uint4(pack2(sum[0] / all, sum[1] / all), pack2(sum[2] / all, sum[3] / all), pack2(sum[4] / all, sum[5] / all), pack2(sum[6] / all, sum[7] / all));
}
