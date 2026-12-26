#include <cuda_fp16.h>
#include <stdint.h>
#include "tensor_core.h"

// TripoSR's NeRF decoder on the regular marching-cubes grid, one fused kernel (the portable `density_grid` after the
// per-plane first layer). Point (i, j, k) of the r^3 grid starts from the fp32 per-plane maps of the first layer,
// h = fp16((xy[i, j] + xz[i, k]) + yz[j, k]) (xy holds the bias), then SiLU and the 64 x 64 fp16 hidden layers with
// SiLU stay in registers: each warp runs 32 points (two m16 tiles) through mma.sync m16n8k16 (fp16 in, fp32 or
// fp16 sums), the accumulator of one layer is the A operand of the next. The roundings of the portable path are
// kept: each layer's output + bias rounded to fp16, SiLU in fp32 rounded to fp16; the density row in fp32 and
// exp(min(raw, 80) - 1).

constexpr int D = 64;      // decoder width
constexpr int MT = 2;      // m16 tiles per warp
constexpr int NT = D / 8;  // n8 tiles of a layer
constexpr int KT = D / 16; // k16 tiles of a layer

__device__ __forceinline__ float silu(float x) { return __fdividef(x, 1.f + __expf(-x)); }

__device__ __forceinline__ float r16(float x) { return __half2float(__float2half_rn(x)); }

__device__ __forceinline__ uint32_t pack(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
}

// SiLU of fp16-rounded values, rounded to fp16, as an A-fragment register.
__device__ __forceinline__ uint32_t act(float v0, float v1) { return pack(silu(r16(v0)), silu(r16(v1))); }

// xy, xz, yz: [r, r, 64] fp32 first-layer maps; wf: the hidden weights in fragment order ([layers, KT, NT, 32] uint2,
// see triposr_ops.py); bias: [layers, 64] fp32; wl: [64] fp32 density row; bl: [1] fp32; out: [r, r, r] fp32.
// Dynamic shared memory: layers * (KT * NT * 32 * 8 + 64 * 4) + 64 * 4 bytes.
// SUM16: every two k16 tiles are summed in fp16 and then added in fp32 (GeForce: fp16 sums run at twice the rate).
template <bool SUM16>
__device__ __forceinline__ void mlp(const float* __restrict__ xy, const float* __restrict__ xz,
        const float* __restrict__ yz, const uint2* __restrict__ wf, const float* __restrict__ bias,
        const float* __restrict__ wl, const float* __restrict__ bl, float* __restrict__ out, int r, int layers,
        long long total) {
    extern __shared__ uint2 smem[];
    uint2* sw = smem;
    float* sb = reinterpret_cast<float*>(sw + layers * KT * NT * 32);
    float* sl = sb + layers * D;
    for (int i = threadIdx.x; i < layers * KT * NT * 32; i += blockDim.x) sw[i] = wf[i];
    for (int i = threadIdx.x; i < layers * D; i += blockDim.x) sb[i] = bias[i];
    for (int i = threadIdx.x; i < D; i += blockDim.x) sl[i] = wl[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const float b_last = bl[0];
    const long long r2 = (long long)r * r;
    const long long warps = (long long)gridDim.x * (blockDim.x >> 5);
    for (long long base = ((long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * (16 * MT); base < total;
            base += warps * 16 * MT) {
        uint32_t a[MT][KT][4];
        // first layer: the three plane maps, rows g and g + 8 of each m tile
#pragma unroll
        for (int m = 0; m < MT; ++m) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                long long p = base + m * 16 + g + h * 8;
                if (p >= total) p = total - 1;  // tail rows: computed, not stored
                const int i = (int)(p / r2), j = (int)((p / r) % r), k = (int)(p % r);
                const float* pxy = xy + ((long long)i * r + j) * D;
                const float* pxz = xz + ((long long)i * r + k) * D;
                const float* pyz = yz + ((long long)j * r + k) * D;
#pragma unroll
                for (int kt = 0; kt < KT; ++kt) {
#pragma unroll
                    for (int hi = 0; hi < 2; ++hi) {
                        const int c = kt * 16 + hi * 8 + 2 * t;
                        const float2 u = __ldg(reinterpret_cast<const float2*>(pxy + c));
                        const float2 v = __ldg(reinterpret_cast<const float2*>(pxz + c));
                        const float2 w = __ldg(reinterpret_cast<const float2*>(pyz + c));
                        a[m][kt][hi * 2 + h] = act((u.x + v.x) + w.x, (u.y + v.y) + w.y);
                    }
                }
            }
        }
        float acc[MT][NT][4];
        uint32_t part[MT][NT][2] = {};
        for (int l = 0; l < layers; ++l) {
            const uint2* lw = sw + l * KT * NT * 32;
            const float* lb = sb + l * D;
#pragma unroll
            for (int m = 0; m < MT; ++m)
#pragma unroll
                for (int n = 0; n < NT; ++n) acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.f;
#pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const uint2 b = lw[(kt * NT + n) * 32 + lane];
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        if constexpr (!SUM16) {
                            mma16816(acc[m][n], a[m][kt], b.x, b.y);
                        } else {
                            mma16816(part[m][n], a[m][kt], b.x, b.y);
                            if (kt & 1) {
#pragma unroll
                                for (int h = 0; h < 2; ++h) {
                                    const __half2 s = *reinterpret_cast<const __half2*>(&part[m][n][h]);
                                    acc[m][n][2 * h] += __low2float(s);
                                    acc[m][n][2 * h + 1] += __high2float(s);
                                    part[m][n][h] = 0;
                                }
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const float b0 = lb[n * 8 + 2 * t], b1 = lb[n * 8 + 2 * t + 1];
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    // C of n tile n -> A of k tile n / 2: rows g / g + 8, low / high 8 columns
                    a[m][n >> 1][(n & 1) * 2] = act(acc[m][n][0] + b0, acc[m][n][1] + b1);
                    a[m][n >> 1][(n & 1) * 2 + 1] = act(acc[m][n][2] + b0, acc[m][n][3] + b1);
                }
            }
        }
        // density row in fp32 over the fp16 activations
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            float s0 = 0.f, s1 = 0.f;
#pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
#pragma unroll
                for (int hi = 0; hi < 2; ++hi) {
                    const int c = kt * 16 + hi * 8 + 2 * t;
                    const __half2 x0 = *reinterpret_cast<const __half2*>(&a[m][kt][hi * 2]);
                    const __half2 x1 = *reinterpret_cast<const __half2*>(&a[m][kt][hi * 2 + 1]);
                    s0 += __low2float(x0) * sl[c] + __high2float(x0) * sl[c + 1];
                    s1 += __low2float(x1) * sl[c] + __high2float(x1) * sl[c + 1];
                }
            }
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
            if (t == 0) {
                const long long p0 = base + m * 16 + g, p1 = p0 + 8;
                if (p0 < total) out[p0] = expf(fminf(s0 + b_last, 80.f) - 1.f);
                if (p1 < total) out[p1] = expf(fminf(s1 + b_last, 80.f) - 1.f);
            }
        }
    }
}

#define GRID_MLP(name, sum16) \
    extern "C" __global__ void __launch_bounds__(256) name(const float* xy, const float* xz, const float* yz, \
            const uint2* wf, const float* bias, const float* wl, const float* bl, float* out, int r, int layers, \
            long long total) { \
        mlp<sum16>(xy, xz, yz, wf, bias, wl, bl, out, r, layers, total); \
    }
GRID_MLP(grid_mlp, false)
GRID_MLP(grid_mlp16, true)
