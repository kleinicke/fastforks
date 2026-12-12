#include <cuda_fp16.h>
#include <stdint.h>

// Layout passes around a float32 2-D FFT block in a half-precision channels-last network (LaMa's Fourier units):
// cuFFT transforms contiguous (h, w) planes several times faster than strided channels-last ones, and PyTorch's
// generic transposing copies are slow on small GPUs (the Orin Nano: ~10 GB/s). All three passes only move and cast
// (one rounding to fp16 in `planes_to_cl`, as `Tensor.half()`), the bias + ReLU being the fp32 ops PyTorch runs.
//
// cl_to_planes: fp16 (b, p, c) (channels-last pixels) -> fp32 (b, c, p) (NCHW planes), 32 x 32 shared-memory tiles.
// planes_to_cl: fp32 (b, c, p) -> fp16 (b, p, c), the reverse.
//   grid (ceil(c / 32), ceil(p / 32), b), block (32, 8).
// interleave_bias_relu: fp32 (b, c, 2, p) -> (b, c, p, 2) with `relu(v + bias[2 * ch + k])` (k: real, imaginary),
//   the 1x1 spectral conv's planar output back to interleaved complex for cuFFT. grid (ceil(p / 256), c, b), block 256.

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

extern "C" __global__ void planes_to_cl(const float* __restrict__ in, __half* __restrict__ out, int p, int c) {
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
        if (pp < p && cc < c) out[base + (int64_t)pp * c + cc] = __float2half_rn(tile[threadIdx.x][i]);
    }
}

__device__ __forceinline__ float relu(float v) { return v < 0.f ? 0.f : v; }  // NaN passes, as torch.relu

extern "C" __global__ void interleave_bias_relu(const float* __restrict__ in, float2* __restrict__ out,
                                                const float* __restrict__ bias, int p, int c) {
    const int pp = blockIdx.x * blockDim.x + threadIdx.x;
    if (pp >= p) return;
    const int ch = blockIdx.y;
    const int64_t bc = (int64_t)blockIdx.z * c + ch;
    const float* src = in + bc * 2 * p;
    out[bc * p + pp] = make_float2(relu(src[pp] + bias[2 * ch]), relu(src[p + pp] + bias[2 * ch + 1]));
}
