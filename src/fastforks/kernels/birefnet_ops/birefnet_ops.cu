// BiRefNet's full-resolution detail branch as one pass: the decoder's `ipt_blk1` (conv 3 -> M 3x3, conv M -> C 3x3,
// zero padding 1, no activation between) and the final 1x1 projection's C -> 1 part are linear, so per output pixel p
//   out(p) += b0 + sum_{d in 3x3, q = p + d inside the image} (B[d] + sum_{c < 3, e in 3x3} W[d][c][e] x_c(q + e)),
// x zero outside the image (conv1's padding) and the q outside skipped (conv_out's padding of conv1's output):
// exactly the three convs, with W, B, b0 folded in float64 on the host (`birefnet_ops.fold_detail`). float32
// accumulation from the fp16 image; `out` (float32, the resized head of the rest of the projection) gets the sum.
// One 32 x 8 block per tile, the 36 x 12 halo of the 3 channels and the 253 weights in shared memory.
// SPDX-License-Identifier: Apache-2.0
#include <cuda_fp16.h>

namespace {
constexpr int TX = 32, TY = 8, HALO = 2, SX = TX + 2 * HALO, SY = TY + 2 * HALO;
constexpr int NW = 9 * 27, NB = 9, NWTS = NW + NB + 1;
}  // namespace

extern "C" __global__ void __launch_bounds__(TX * TY)
    detail_head(const __half* __restrict__ x, long long sn, long long sc, long long sh, long long sw,
                const float* __restrict__ wts, float* __restrict__ out, int h, int w) {
    __shared__ float tile[3][SY][SX];
    __shared__ float wk[NWTS];
    const int tid = threadIdx.y * TX + threadIdx.x;
    for (int i = tid; i < NWTS; i += TX * TY) wk[i] = wts[i];
    const int n = blockIdx.z, x0 = blockIdx.x * TX, y0 = blockIdx.y * TY;
    const __half* xn = x + n * sn;
    for (int k = tid; k < 3 * SY * SX; k += TX * TY) {
        const int c = k / (SY * SX), r = k - c * (SY * SX), ty = r / SX, tx = r - ty * SX;
        const int gy = y0 + ty - HALO, gx = x0 + tx - HALO;
        float v = 0.f;
        if (gy >= 0 && gy < h && gx >= 0 && gx < w) v = __half2float(xn[c * sc + gy * sh + gx * sw]);
        tile[c][ty][tx] = v;
    }
    __syncthreads();
    const int px = x0 + threadIdx.x, py = y0 + threadIdx.y;
    if (px >= w || py >= h) return;
    float acc = 0.f;
#pragma unroll
    for (int dy = 0; dy < 3; ++dy) {
        const int qy = py + dy - 1;
        if (qy < 0 || qy >= h) continue;
#pragma unroll
        for (int dx = 0; dx < 3; ++dx) {
            const int qx = px + dx - 1;
            if (qx < 0 || qx >= w) continue;
            const float* wd = wk + (dy * 3 + dx) * 27;
            float s = wk[NW + dy * 3 + dx];
#pragma unroll
            for (int c = 0; c < 3; ++c)
#pragma unroll
                for (int ey = 0; ey < 3; ++ey)
#pragma unroll
                    for (int ex = 0; ex < 3; ++ex)
                        s = fmaf(wd[c * 9 + ey * 3 + ex], tile[c][threadIdx.y + dy + ey][threadIdx.x + dx + ex], s);
            acc += s;
        }
    }
    float* o = out + (long long)n * h * w + (long long)py * w + px;
    *o += acc + wk[NW + NB];
}
