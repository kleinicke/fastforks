// The convs of a ConvGRU with the gate math in the epilogue: nothing but z, r h and the new state goes to memory. With
// v = conv(x, w) + bias + ctx (the context network's share, or null) at output row p:
//   gates (K = split + channels of h): z[p, n] = sigmoid(v), n < split; rh[p, n - split] = sigmoid(v) h[p, n - split]
//   state (split 0): new = h + z (tanh(v) - h), with `att` blended: new + att[p] (other - new); to `y`, may be h, and `y2`
// Each buffer has its own row stride: they are channel slices of the next convs' inputs.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

struct EpiArgs {
    int split;
    int cs, hs, zs, os, ys, y2s;
    const __half *ctx, *h, *other, *att;
    __half *z, *y, *y2;  // gates: y is rh
};
#include "fused_conv.h"

DEVICE void store(EpiArgs const& a, long long p, int n, int N, float (&v)[8]) {
    if (a.ctx) add(v, at8(a.ctx + p * a.cs + n));
    if (a.split) {
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = sigmoid(v[k]);
        if (n >= a.split) mul(v, at8(a.h + p * a.hs + n - a.split));
        put8(n < a.split ? a.z + p * a.zs + n : a.y + p * a.ys + n - a.split, pack(v));
        return;
    }
    const uint4 z = at8(a.z + p * a.zs + n), h = at8(a.h + p * a.hs + n);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float old = __half2float(reinterpret_cast<const Hf*>(&h)[k]);
        v[k] = old + __half2float(reinterpret_cast<const Hf*>(&z)[k]) * (tangent(v[k]) - old);
    }
    if (a.att) {
        const float share = __half2float(a.att[p]);
        const uint4 other = at8(a.other + p * a.os + n);
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] += share * (__half2float(reinterpret_cast<const Hf*>(&other)[k]) - v[k]);
    }
    const uint4 y = pack(v);
    put8(a.y + p * a.ys + n, y);
    if (a.y2) put8(a.y2 + p * a.y2s + n, y);
}

// x [N, H, W, C], w [K, R, S, C] fp16, bias fp32 [K] or null, stride 1; at multiples of 16 bytes: 0 (ran), 1 (unsupported
// geometry), -1 (unknown tile) or 2 / 3 (CUDA error)
extern "C" int gru_conv(int cfg, const void* x, const void* w, const void* bias, int N, int H, int W, int C, int K, int R, int S,
                        int ph, int pw, const EpiArgs* e, cudaStream_t s) {
    return run_conv(cfg, conv2d(x, w, N, H, W, C, K, R, S, ph, pw, 1, 1, nullptr, nullptr, bias), *e, s);
}
