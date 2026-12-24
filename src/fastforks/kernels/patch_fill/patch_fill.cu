// Hole filling of small maps (FastForks): in each step the empty cells next to filled ones become their 3x3 neighbours'
// mean. A block works on one g x g map, a thread on one cell, in shared memory with an empty border.
#include <stdint.h>

constexpr int W = 14 + 2;  // of the largest map

extern "C" __global__ void patch_fill(const float* __restrict__ heat, const uint8_t* __restrict__ valid,
                                      float* __restrict__ out, int g, int steps) {
    __shared__ float h[2][W * W], v[2][W * W];  // the values (0: empty), 1: filled
    const int t = threadIdx.x, cells = g * g, at = (t / g + 1) * W + t % g + 1;
    const bool on = t < cells;
    const int64_t src = int64_t(blockIdx.x) * cells + t;
    h[0][t] = h[1][t] = v[0][t] = v[1][t] = 0.f;
    __syncthreads();
    bool full = !on || valid[src];
    float x = on ? heat[src] : 0.f;
    if (on && full) h[0][at] = x, v[0][at] = 1.f;
    for (int s = 0; s < steps; ++s) {
        if (__syncthreads_and(full)) break;
        const float *hs = h[s & 1], *vs = v[s & 1];
        if (!full) {
            float sum = 0.f, n = 0.f;
            for (int r = -W; r <= W; r += W)
                for (int c = -1; c <= 1; ++c) sum += hs[at + r + c], n += vs[at + r + c];
            if (n > 0.f) x = sum / n, full = true;
        }
        if (on && full) h[~s & 1][at] = x, v[~s & 1][at] = 1.f;
    }
    if (on) out[src] = x;
}
