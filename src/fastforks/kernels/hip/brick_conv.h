// `../brick_conv.h` for AMD GPUs: the same input, output and moments, by the tiles of `Winograd` (`fvm_volume_conv` in `fvm_conv.hip.cu`).
// The structs are the ones the library's C API takes.
#pragma once
#include "fused_conv.h"

struct Volume {  // the input: one volume of C channels or two that are concatenated, C[0] + C[1]
    const Hf* x[2];
    const float2* scale[2];  // [N, C]: x * scale.x + scale.y, then a leaky ReLU (slope <= 1), before the convolution; null: x itself
    float slope[2];
    int C[2], D[2];  // channels; planes from an image to the next
    int up[3];       // x[0] may hold cells of (1 << up) voxels, [N, D >> up, H >> up, W >> up, cell, C]: an upsampling before its scatter
};
// y[N, O, H, W, K] = act((x[N, D, H, W, C] * w[K, 3, 3, 3, C] + bias) * scale + shift + res), `after`: relu(act(...) + res): the planes
// first .. first + O of D, zeros around the volume
struct BrickConv {
    Volume x;
    const Hf *w, *bias;
    const float *scale, *shift;
    const Hf* res;
    Hf* y;
    float4* moments;  // [N, runs, K] or null; of a run of tiles: some value v, the sums of y - v and (y - v)^2, the number of voxels
    int N, D, H, W, C, K, O, first, act, after;
    int stages, run, runs;  // 16 channels each; tiles a block computes one after the other; runs per image
};

static int brick_plan(BrickConv&) { return 0; }
template <class Sum>
static int brick_conv(BrickConv const&, cudaStream_t) { return 1; }

// scale [N, K]: scale and shift of an instance norm with weight and bias w, b [K] from the moments of the volumes
__global__ void brick_norm(const float4* __restrict__ moments, float2* __restrict__ scale, const Hf* __restrict__ w, const Hf* __restrict__ b,
                           int runs, int K, float eps) {
    __shared__ float3 part[8][32];
    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32, c = blockIdx.x * 32 + lane;
    moments += (long long)blockIdx.y * runs * K + min(c, K - 1);
    const float from = moments->x;
    float3 all = {0, 0, 0};
    for (int i = wave; i < runs; i += 64) {
        float4 a[8];  // all loads before their use: they do not wait for each other
#pragma unroll
        for (int j = 0; j < 8; ++j) a[j] = moments[(long long)min(i + j * 8, runs - 1) * K];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const bool in = i + j * 8 < runs;
            const float d = a[j].x - from;
            all.x += in ? fmaf(d, a[j].w, a[j].y) : 0.f, all.y += in ? fmaf(d, fmaf(d, a[j].w, 2.f * a[j].y), a[j].z) : 0.f, all.z += in ? a[j].w : 0.f;
        }
    }
    part[wave][lane] = all;
    __syncthreads();
    if (wave || c >= K) return;
#pragma unroll
    for (int i = 1; i < 8; ++i) all.x += part[i][lane].x, all.y += part[i][lane].y, all.z += part[i][lane].z;
    const float mean = all.x / all.z, s = __half2float(w[c]) * rsqrtf(fmaxf(all.y / all.z - mean * mean, 0.f) + eps);
    scale[(long long)blockIdx.y * K + c] = make_float2(s, fmaf(-(from + mean), s, __half2float(b[c])));
}
