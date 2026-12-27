// `../brick_conv.h` for AMD GPUs, where no volume is computed from bricks: `conv_ops.fits_brick` says no, and its 3x3x3
// convolutions run as the others (`fused_conv.h`). The structs are the ones the library's C API takes.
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
// Its input are the moments of a brick convolution: never launched
__global__ void brick_norm(const float4*, float2*, const Hf*, const Hf*, int, int, float) { __builtin_trap(); }
