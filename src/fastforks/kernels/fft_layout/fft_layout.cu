#include <cuda_fp16.h>
#include <stdint.h>

// Layout passes around a float32 2-D FFT block in a half-precision channels-last network (LaMa's Fourier units):
// cuFFT transforms contiguous (h, w) planes several times faster than strided channels-last ones, and PyTorch's
// generic transposing copies are slow on small GPUs (the Orin Nano: ~10 GB/s). All three passes only move and cast
// (one rounding to fp16 in `planes_to_cl`, as `Tensor.half()`), the bias + ReLU being the fp32 ops PyTorch runs.
//
// cl_to_planes: fp16 (b, p, c) (channels-last pixels) -> fp32 (b, c, p) (NCHW planes), 32 x 32 shared-memory tiles.
// planes_to_cl: fp32 (b, c, p) -> fp16 (b, p, c), the reverse; with `res` (fp16 (b, p, c), else null) it stores
//   `res + y.half()` as PyTorch's fp16 add does (both widened to fp32, one rounding): SpectralTransform's `x + fu(x)`.
//   grid (ceil(c / 32), ceil(p / 32), b), block (32, 8).
// spectrum_to_rows: complex64 (b, c, p) -> half2 (b, p, c) times `scale` (a power of two: exact): the rfft's
//   spectrum as the rows of the spectral 1x1 conv's GEMM (input channel 2 * ch + re / im, as upstream's permute).
// rows_to_spectrum: half2 (b, p, c) (the GEMM's output rows) -> complex64 (b, c, p) with `relu(v * scale + bias) * post`
//   (post > 0: an unnormalised inverse FFT's 1 / sqrt(n)).
//   Both: 32 x 32 shared-memory tiles of 8-byte elements, grid (ceil(c / 32), ceil(p / 32), b), block (32, 8).
// reflect_pad_cl: `F.pad(x, (p, p, p, p), mode="reflect")` of fp16 channels-last x (c % 8 == 0) in one pass, 8 channels
//   (16 bytes) a thread; PyTorch's slice-copy version takes five strided passes. grid (ceil(wo * c / 8 / 256), ho, b).
// bias_relu_cl: in place `relu(x + bias)` of fp16 channels-last x (c % 8 == 0), fp16 bias [c]: PyTorch's `add_` then
//   `relu_` bits (one fp32 add, one rounding, the max) in one vectorised pass instead of a broadcasting add (which
//   PyTorch runs unvectorised on channels-last maps) and a ReLU. Grid-stride over the 8-channel groups.

#define TILE 32
#define ROWS 8

extern "C" __global__ void cl_to_planes(const __half* __restrict__ in, float* __restrict__ out, int p, int c) {
    __shared__ float tile[TILE][TILE + 1];
    const int64_t base = (int64_t)blockIdx.z * p * c;
    const int c0 = blockIdx.x * TILE, p0 = blockIdx.y * TILE;
    for (int i = threadIdx.y; i < TILE; i += ROWS) {
        const int pp = p0 + i, cc = c0 + threadIdx.x;
        if (pp < p && cc < c) tile[i][threadIdx.x] = __half2float(in[base + (int64_t)pp * c + cc]);
    }
    __syncthreads();
    for (int i = threadIdx.y; i < TILE; i += ROWS) {
        const int cc = c0 + i, pp = p0 + threadIdx.x;
        if (pp < p && cc < c) out[base + (int64_t)cc * p + pp] = tile[threadIdx.x][i];
    }
}

extern "C" __global__ void planes_to_cl(const float* __restrict__ in, const __half* __restrict__ res,
                                        __half* __restrict__ out, int p, int c) {
    __shared__ float tile[TILE][TILE + 1];
    const int64_t base = (int64_t)blockIdx.z * p * c;
    const int c0 = blockIdx.x * TILE, p0 = blockIdx.y * TILE;
    for (int i = threadIdx.y; i < TILE; i += ROWS) {
        const int cc = c0 + i, pp = p0 + threadIdx.x;
        if (pp < p && cc < c) tile[i][threadIdx.x] = in[base + (int64_t)cc * p + pp];
    }
    __syncthreads();
    for (int i = threadIdx.y; i < TILE; i += ROWS) {
        const int pp = p0 + i, cc = c0 + threadIdx.x;
        if (pp < p && cc < c) {
            const int64_t o = base + (int64_t)pp * c + cc;
            const __half y = __float2half_rn(tile[threadIdx.x][i]);
            out[o] = res ? __float2half_rn(__half2float(res[o]) + __half2float(y)) : y;
        }
    }
}

__device__ __forceinline__ float relu(float v) { return v < 0.f ? 0.f : v; }  // NaN passes, as torch.relu

extern "C" __global__ void spectrum_to_rows(const float2* __restrict__ in, __half2* __restrict__ out, int p, int c,
                                            float scale) {
    __shared__ float2 tile[TILE][TILE + 1];
    const int64_t base = (int64_t)blockIdx.z * p * c;
    const int c0 = blockIdx.x * TILE, p0 = blockIdx.y * TILE;
    for (int i = threadIdx.y; i < TILE; i += ROWS) {
        const int cc = c0 + i, pp = p0 + threadIdx.x;
        if (pp < p && cc < c) tile[i][threadIdx.x] = in[base + (int64_t)cc * p + pp];
    }
    __syncthreads();
    for (int i = threadIdx.y; i < TILE; i += ROWS) {
        const int pp = p0 + i, cc = c0 + threadIdx.x;
        if (pp < p && cc < c) {
            const float2 v = tile[threadIdx.x][i];
            out[base + (int64_t)pp * c + cc] = __floats2half2_rn(v.x * scale, v.y * scale);
        }
    }
}

extern "C" __global__ void rows_to_spectrum(const __half2* __restrict__ in, float2* __restrict__ out,
                                            const float* __restrict__ bias, int p, int c, float scale, float post) {
    __shared__ float2 tile[TILE][TILE + 1];
    const int64_t base = (int64_t)blockIdx.z * p * c;
    const int c0 = blockIdx.x * TILE, p0 = blockIdx.y * TILE;
    for (int i = threadIdx.y; i < TILE; i += ROWS) {
        const int pp = p0 + i, cc = c0 + threadIdx.x;
        if (pp < p && cc < c) tile[i][threadIdx.x] = __half22float2(in[base + (int64_t)pp * c + cc]);
    }
    __syncthreads();
    for (int i = threadIdx.y; i < TILE; i += ROWS) {
        const int cc = c0 + i, pp = p0 + threadIdx.x;
        if (pp < p && cc < c) {
            const float2 v = tile[threadIdx.x][i];
            out[base + (int64_t)cc * p + pp] =
                make_float2(relu(v.x * scale + bias[2 * cc]) * post, relu(v.y * scale + bias[2 * cc + 1]) * post);
        }
    }
}

__device__ __forceinline__ int reflect(int i, int n) { return i < 0 ? -i : (i >= n ? 2 * n - 2 - i : i); }

extern "C" __global__ void reflect_pad_cl(const uint4* __restrict__ in, uint4* __restrict__ out, int h, int w, int c8,
                                          int p) {
    const int wo = w + 2 * p, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= wo * c8) return;
    const int oy = blockIdx.y, ox = i / c8, cv = i - ox * c8;
    const int iy = reflect(oy - p, h), ix = reflect(ox - p, w);
    const int64_t b = blockIdx.z;
    out[((b * (h + 2 * p) + oy) * wo + ox) * c8 + cv] = __ldg(in + ((b * h + iy) * w + ix) * c8 + cv);
}

extern "C" __global__ void bias_relu_cl(uint4* __restrict__ x, const uint4* __restrict__ bias, int64_t n8, int c8) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n8; i += int64_t(gridDim.x) * blockDim.x) {
        uint4 v = x[i];
        const uint4 b = __ldg(bias + i % c8);
        __half2* hv = reinterpret_cast<__half2*>(&v);
        const __half2* hb = reinterpret_cast<const __half2*>(&b);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 a = __half22float2(hv[j]), c = __half22float2(hb[j]);
            hv[j] = __floats2half2_rn(fmaxf(a.x + c.x, 0.f), fmaxf(a.y + c.y, 0.f));
        }
        x[i] = v;
    }
}
