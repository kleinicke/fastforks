// EMA-VFI's glue around its convolutions, one pass each: the inter-frame window attention, the flow heads' inputs, the
// flow update with the warp of both frames, the first U-Net input and the blend. Maps are channels-last, features fp16,
// frames, flow (4 channels: to the first and to the second frame) and mask fp32.
#include <cuda_fp16.h>
#include <stdint.h>
#include "tensor_core.h"

#define DEVICE __device__ __forceinline__
using Hf = __half;

DEVICE uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVICE void ldsm(uint32_t at, uint32_t (&r)[4]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
}
DEVICE void ldsm_t(uint32_t at, uint32_t (&r)[4]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(at));
}
DEVICE uint32_t pack2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}
DEVICE float exp2_(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
DEVICE float warp_sum(float x) {  // over the 4 threads that share a row of a fragment
    x += __shfl_xor_sync(0xffffffffu, x, 1);
    return x + __shfl_xor_sync(0xffffffffu, x, 2);
}
DEVICE float warp_max(float x) {
    x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1));
    return fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2));
}

// ---------------------------------------------------------------- attention
// P = softmax(scale Q K^T + mask) per 7 x 7 window and head; app = P V, motion = P C - C. Q and C are of the window's own
// frame, K and V of the other one ([2 B] images: the first frames, then the second ones). All maps in image order, rows of
// tokens [2 B, H * W, .]; the windows are those of the map zero-padded (centred, `top` and `left` tokens before it) to
// multiples of 7 and rolled by -shift. `pad`: what a padding token has for q, k, v [3, heads * 32] and c [heads * E].
// Upstream adds -100 to the scores of tokens in another region: those of the padding by the position before the roll,
// those of the shift by the one after it, both as positions in the grid of windows.
constexpr int WS = 7, N = WS * WS, D = 32, ROWS = 64, THREADS = 128;  // 4 warps x 16 rows, the last 15 are zeros
constexpr float LOG2E = 1.4426950408889634f;

// Swizzled rows: the 8 rows of an ldmatrix use all banks
DEVICE int wide(int row, int chunk) { return row * D + ((chunk ^ ((row >> 1) & 3)) << 3); }
DEVICE int slim(int row, int chunk) { return row * 16 + ((chunk ^ ((row >> 2) & 1)) << 3); }

template <int E>
DEVICE void attend(const Hf* q, const Hf* kv, const Hf* cor, const Hf* pad, Hf* app, Hf* motion, int images, int H, int W,
                   int shift, float scale) {
    __shared__ __align__(128) Hf sQ[ROWS * D], sK[ROWS * D], sV[ROWS * D], sC[ROWS * 16];
    __shared__ int region[ROWS];
    const int h = blockIdx.x, C = gridDim.x * D, md = gridDim.x * E;
    const int nx = (W + WS - 1) / WS, ny = (H + WS - 1) / WS, Hp = ny * WS, Wp = nx * WS, top = (Hp - H) / 2, left = (Wp - W) / 2;
    const int w = blockIdx.y % (nx * ny), image = blockIdx.y / (nx * ny), other = (image + images / 2) % images;
    const int wy = w / nx * WS, wx = w % nx * WS;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    auto token = [&](int t) {  // of the image, -1 for padding
        int y = wy + t / WS + shift, x = wx + t % WS + shift;
        y -= (y >= Hp ? Hp : 0) + top;
        x -= (x >= Wp ? Wp : 0) + left;
        return y >= 0 && y < H && x >= 0 && x < W ? y * W + x : -1;
    };
    auto part = [&](int at, int before, int size, int padded) {
        const int a = (at >= before) + (at >= before + size), b = shift ? (at >= padded - WS) + (at >= padded - shift) : 0;
        return a * 3 + b;
    };
    if (tid < N) region[tid] = part(wy + tid / WS, top, H, Hp) * 9 + part(wx + tid % WS, left, W, Wp);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int c = tid + i * THREADS, row = c >> 2, chunk = c & 3, s = wide(row, chunk), at = row < N ? token(row) : -1;
        const Hf* p = pad + h * D + chunk * 8;
        const Hf* o = kv + ((long long)other * H * W + at) * 2 * C + h * D + chunk * 8;
        cp16(smem_u32(sQ + s), at < 0 ? p : q + ((long long)image * H * W + at) * C + h * D + chunk * 8, row < N);
        cp16(smem_u32(sK + s), at < 0 ? p + C : o, row < N);
        cp16(smem_u32(sV + s), at < 0 ? p + 2 * C : o + C, row < N);
    }
    {
        const int row = tid >> 1, chunk = tid & 1, at = row < N ? token(row) : -1;
        const bool ok = row < N && chunk < E / 8;
        cp16(smem_u32(sC + slim(row, chunk)), (at < 0 ? pad + 3 * C : cor + (long long)at * md) + h * E + (ok ? chunk * 8 : 0), ok);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    const int r0 = warp * 16, pair = lane & 3, ra = r0 + (lane >> 2), rb = ra + 8;
    uint32_t a[2][4], b[4];
#pragma unroll
    for (int i = 0; i < 2; ++i) ldsm(smem_u32(sQ + wide(r0 + (lane & 15), i * 2 + (lane >> 4))), a[i]);
    float s[8][4] = {};
#pragma unroll
    for (int t = 0; t < 8; t += 2)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            ldsm(smem_u32(sK + wide((t + (lane >> 4)) * 8 + (lane & 7), i * 2 + ((lane >> 3) & 1))), b);
            mma16816(s[t], a[i], b[0], b[1]);
            if (t < 6) mma16816(s[t + 1], a[i], b[2], b[3]);
        }
    const bool cut = region[0] != region[N - 1];  // a window with several regions differs in its corners
    const int own_a = region[min(ra, N - 1)], own_b = region[min(rb, N - 1)];
    float most_a = -1e30f, most_b = -1e30f;
#pragma unroll
    for (int t = 0; t < 7; ++t)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int column = t * 8 + pair * 2 + j;
            s[t][j] *= scale * LOG2E, s[t][2 + j] *= scale * LOG2E;
            if (column >= N) s[t][j] = s[t][2 + j] = -1e30f;
            else if (cut) {
                const int there = region[column];
                if (there != own_a) s[t][j] -= 100.f * LOG2E;
                if (there != own_b) s[t][2 + j] -= 100.f * LOG2E;
            }
            most_a = fmaxf(most_a, s[t][j]), most_b = fmaxf(most_b, s[t][2 + j]);
        }
    most_a = warp_max(most_a), most_b = warp_max(most_b);
    float sum_a = 0.f, sum_b = 0.f;
    uint32_t p[4][4];
    p[3][2] = p[3][3] = 0;
#pragma unroll
    for (int t = 0; t < 7; ++t) {
        const float p0 = exp2_(s[t][0] - most_a), p1 = exp2_(s[t][1] - most_a);
        const float p2 = exp2_(s[t][2] - most_b), p3 = exp2_(s[t][3] - most_b);
        sum_a += p0 + p1, sum_b += p2 + p3;
        p[t / 2][t % 2 * 2] = pack2(p0, p1), p[t / 2][t % 2 * 2 + 1] = pack2(p2, p3);
    }
    sum_a = 1.f / warp_sum(sum_a), sum_b = 1.f / warp_sum(sum_b);
    float v[4 + E / 8][4] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = i * 16 + (lane & 15);
#pragma unroll
        for (int u = 0; u < 4; u += 2) {
            ldsm_t(smem_u32(sV + wide(row, u + (lane >> 4))), b);
            mma16816(v[u], p[i], b[0], b[1]);
            mma16816(v[u + 1], p[i], b[2], b[3]);
        }
        ldsm_t(smem_u32(sC + slim(row, lane >> 4)), b);
        mma16816(v[4], p[i], b[0], b[1]);
        if (E == 16) mma16816(v[3 + E / 8], p[i], b[2], b[3]);
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 4 + E / 8; ++u) {
        v[u][0] *= sum_a, v[u][1] *= sum_a, v[u][2] *= sum_b, v[u][3] *= sum_b;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int row = j ? rb : ra;
            if (u < 4) *reinterpret_cast<uint32_t*>(sQ + wide(row, u) + pair * 2) = pack2(v[u][2 * j], v[u][2 * j + 1]);
            else {
                Hf* c = sC + slim(row, u - 4) + pair * 2;
                *reinterpret_cast<uint32_t*>(c) = pack2(v[u][2 * j] - __half2float(c[0]), v[u][2 * j + 1] - __half2float(c[1]));
            }
        }
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 2 + E / 8; ++i) {
        const bool m = i >= 2;
        const int row = r0 + (m ? E == 8 ? lane & 15 : lane >> 1 : i * 8 + (lane >> 2)), chunk = m ? E == 8 ? 0 : lane & 1 : lane & 3;
        if (row >= N || (m && (E == 8 ? lane > 15 : i > 2))) continue;
        const int at = token(row);
        if (at < 0) continue;
        const long long to = (long long)image * H * W + at;
        if (m) *reinterpret_cast<uint4*>(motion + to * md + h * E + chunk * 8) = *reinterpret_cast<const uint4*>(sC + slim(row, chunk));
        else *reinterpret_cast<uint4*>(app + to * C + h * D + chunk * 8) = *reinterpret_cast<const uint4*>(sQ + wide(row, chunk));
    }
}

#define ATTENTION(E)                                                                                                         \
    extern "C" __global__ void __launch_bounds__(THREADS, 6) attention_w7_##E(                                               \
        const Hf* __restrict__ q, const Hf* __restrict__ kv, const Hf* __restrict__ cor, const Hf* __restrict__ pad,          \
        Hf* __restrict__ app, Hf* __restrict__ motion, int images, int H, int W, int shift, float scale) {                   \
        attend<E>(q, kv, cor, pad, app, motion, images, H, W, shift, scale);                                                 \
    }
ATTENTION(8)
ATTENTION(16)

// ---------------------------------------------------------------- maps
DEVICE uint4 pack8(const float (&v)[8]) {
    __align__(16) Hf h[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = __float2half_rn(v[i]);
    return *reinterpret_cast<const uint4*>(h);
}

// The input of a flow head [n, 4 h, 4 w, 8 packs]: the features of both frames shuffled up by 4 (two PixelShuffle(2)), those of the
// first frame before those of the second one: `depth` motion maps [2 n, h, w, md] times t and 1 - t, then the appearance [2 n, h, w,
// ca]; then both frames, both warped frames, the mask and the flow (the last three only if there is a flow) at full size, resized
// (bilinear) by 1 / 2^shift, and zeros.
extern "C" __global__ void head_input(const Hf* m0, const Hf* m1, const Hf* m2, const Hf* m3, const Hf* a, const float* time,
                                      const float* img0, const float* img1, const float* warped0, const float* warped1,
                                      const float* mask, const float* flow, Hf* out, int n, int h, int w, int md, int depth, int ca,
                                      int packs, int shift) {
    const int H = 4 * h, W = 4 * w;
    const long long total = (long long)n * H * W * packs;
    for (long long i = blockIdx.x * 256ll + threadIdx.x; i < total; i += gridDim.x * 256ll) {
        const long long pixel = i / packs;
        const int c = int(i - pixel * packs) * 8;
        const int q = int(pixel % ((long long)H * W)), image = int(pixel / ((long long)H * W)), y = q / W, x = q % W;
        const int ms = md * depth / 16, as = ca / 16;  // shuffled channels per frame
        float v[8] = {};
        if (c < 2 * (ms + as)) {
            const bool moving = c < 2 * ms;
            const int e = moving ? c : c - 2 * ms, per = moving ? ms : as, side = e >= per, lane = e - side * per;
            const long long at = ((long long)(side * n + image) * h + y / 4) * w + x / 4;
            const int k = 8 * (y & 1) + 4 * (x & 1) + (y & 2) + (x >> 1 & 1);
            const float t = moving ? side ? 1.f - time[image] : time[image] : 1.f;
            const Hf* maps[4] = {m0, m1, m2, m3};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int channel = 16 * (lane + j) + k;
                const Hf* from = moving ? maps[channel / md] + at * md + channel % md : a + at * ca + channel;
                v[j] = t * __half2float(*from);
            }
        } else {
            const int first = c - 2 * (ms + as), f = 1 << shift, corner = shift ? f / 2 - 1 : 0, step = shift ? 1 : 0;
#pragma unroll
            for (int point = 0; point < 4; ++point) {
                const long long at = ((long long)image * (H << shift) + y * f + corner + (point >> 1) * step) * (W << shift) + x * f + corner + (point & 1) * step;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int k = first + j;
                    if (k < 6) v[j] += .25f * (k < 3 ? img0 : img1)[at * 3 + k % 3];
                    else if (flow && k < 12) v[j] += .25f * (k < 9 ? warped0 : warped1)[at * 3 + k % 3];
                    else if (flow && k == 12) v[j] += .25f * mask[at];
                    else if (flow && k < 17) v[j] += .25f * flow[at * 4 + k - 13] / f;
                }
            }
        }
        *reinterpret_cast<uint4*>(out + i * 8) = pack8(v);
    }
}

// As `ema_warp`: the rounded normalized grid of `grid_sample`, then its position in pixels
DEVICE float coordinate(int index, int size, float flow) {
    if (size == 1) return 0.f;
    const float step = 2.f / (size - 1);
    const float base = index < size / 2 ? fmaf(step, index, -1.f) : fmaf(-step, size - index - 1, 1.f);
    const float grid = __fadd_rn(base, __fmul_rn(flow, step));
    return fminf(fmaxf(((grid + 1.f) * .5f) * (size - 1), 0.f), float(size - 1));
}
struct Taps {
    long long at[4];  // pixels
    float w[4];
    DEVICE Taps(float u, float v, int H, int W) {
        const int x0 = int(u), y0 = int(v), x1 = min(x0 + 1, W - 1), y1 = min(y0 + 1, H - 1);
        const float r = u - x0, l = (x0 + 1) - u, b = v - y0, t = (y0 + 1) - v;
        at[0] = (long long)y0 * W + x0, at[1] = (long long)y0 * W + x1, at[2] = (long long)y1 * W + x0, at[3] = (long long)y1 * W + x1;
        w[0] = l * t, w[1] = r * t, w[2] = l * b, w[3] = r * b;
    }
};
DEVICE void warp3(const float* image, const Taps& s, float* out) {
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        float v = s.w[0] * image[s.at[0] * 3 + c];
#pragma unroll
        for (int i = 1; i < 4; ++i) v = fmaf(s.w[i], image[s.at[i] * 3 + c], v);
        out[c] = v;
    }
}

// The update [n, h, w, 8] of a head (flow, mask, 3 unused) enlarged by 2^shift (bilinear; flow in pixels) and added to flow and mask
// (`more`; else stored), and both frames warped by the new flow.
extern "C" __global__ void flow_step(const Hf* update, const float* img0, const float* img1, float4* flow, float* mask, float* warped0,
                                     float* warped1, int n, int h, int w, int shift, int more) {
    const int H = h << shift, W = w << shift, x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const float f = 1.f / float(1 << shift);
    const float u = fmaxf((x + .5f) * f - .5f, 0.f), v = fmaxf((y + .5f) * f - .5f, 0.f);
    const Taps low(u, v, h, w);
    for (int b = blockIdx.z; b < n; b += gridDim.z) {
        const long long image = (long long)b * H * W, at = image + (long long)y * W + x;
        float z[5] = {};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 e = *reinterpret_cast<const uint4*>(update + ((long long)b * h * w + low.at[i]) * 8);
#pragma unroll
            for (int c = 0; c < 5; ++c) z[c] += low.w[i] * __half2float(reinterpret_cast<const Hf*>(&e)[c]);
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) z[c] *= float(1 << shift);
        if (more) {
            const float4 old = flow[at];
            z[0] += old.x, z[1] += old.y, z[2] += old.z, z[3] += old.w, z[4] += mask[at];
        }
        flow[at] = make_float4(z[0], z[1], z[2], z[3]);
        mask[at] = z[4];
        warp3(img0 + image * 3, Taps(coordinate(x, W, z[0]), coordinate(y, H, z[1]), H, W), warped0 + at * 3);
        warp3(img1 + image * 3, Taps(coordinate(x, W, z[2]), coordinate(y, H, z[3]), H, W), warped1 + at * 3);
    }
}

// The first U-Net input [n, H, W, 32 + 2 c]: both frames, both warped frames, the mask, 15 zeros and the flow; then the features
// [2 n, H, W, c] (8 | c) of both frames warped by it. Whole pixels of 32-byte sectors: writes of parts of one are 3 times as slow.
extern "C" __global__ void refine_input(const float* img0, const float* img1, const float* warped0, const float* warped1,
                                        const float* mask, const float4* flow, const Hf* features, Hf* out, int n, int H, int W, int c) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    for (int b = blockIdx.z; b < n; b += gridDim.z) {
        const long long size = (long long)H * W, at = b * size + (long long)y * W + x;
        uint4* to = reinterpret_cast<uint4*>(out + at * (32 + 2 * c));
        const float4 f = flow[at];
        const float3 i0 = reinterpret_cast<const float3*>(img0)[at], i1 = reinterpret_cast<const float3*>(img1)[at];
        const float3 w0 = reinterpret_cast<const float3*>(warped0)[at], w1 = reinterpret_cast<const float3*>(warped1)[at];
        const float v[4][8] = {{i0.x, i0.y, i0.z, i1.x, i1.y, i1.z, w0.x, w0.y}, {w0.z, w1.x, w1.y, w1.z, mask[at]}, {}, {0, 0, 0, 0, f.x, f.y, f.z, f.w}};
#pragma unroll
        for (int i = 0; i < 4; ++i) to[i] = pack8(v[i]);
        to += 4;
#pragma unroll
        for (int side = 0; side < 2; ++side) {
            const Taps s(coordinate(x, W, side ? f.z : f.x), coordinate(y, H, side ? f.w : f.y), H, W);
            const Hf* from = features + (side * n + b) * size * c;
            for (int i = 0; i < c / 8; ++i) {
                float z[8] = {};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint4 e = *reinterpret_cast<const uint4*>(from + s.at[j] * c + i * 8);
#pragma unroll
                    for (int k = 0; k < 8; ++k) z[k] = fmaf(s.w[j], __half2float(reinterpret_cast<const Hf*>(&e)[k]), z[k]);
                }
                *to++ = pack8(z);
            }
        }
    }
}

// The frame [n, 3, H, W]: the warped frames blended by the mask's sigmoid, plus 2 sigmoid(residual) - 1, within 0 ... 1.
extern "C" __global__ void blend(const Hf* residual, const float* mask, const float* warped0, const float* warped1, float* out, int n,
                                 int H, int W, int pitch) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    auto sigmoid = [](float v) { return 1.f / (1.f + __expf(-v)); };
    for (int b = blockIdx.z; b < n; b += gridDim.z) {
        const long long size = (long long)H * W, p = (long long)y * W + x, at = b * size + p;
        const float s = sigmoid(mask[at]);
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            const float l = warped0[at * 3 + c], r = warped1[at * 3 + c];
            const float v = fmaf(s, l - r, r) + 2.f * sigmoid(__half2float(residual[at * pitch + c])) - 1.f;
            out[(b * 3ll + c) * size + p] = fminf(fmaxf(v, 0.f), 1.f);
        }
    }
}
