// 3x3 convolutions (`fused_conv.h`) over channel slices of a packed NHWC buffer with the residual-dense-block epilogues
// fused, for the RRDB networks (Real-ESRGAN / ESRGAN), and dense 3x3 conv + bias + LeakyReLU(0.2) (FILM), ReLU
// (InSPyReNet), PReLU (SRVGGNetCompact) or SiLU / the gated residual (SPAN).
//
// A dense block's growth convolutions read the first c channels of a packed [N, H, W, Cp] buffer and write their 32
// channels right behind them. cuDNN copies such a strided input into a contiguous one before every convolution (and
// would copy a strided output too); here x is read in place (pixel stride xs) and the epilogue stores into the slice
// (pixel stride ds). With v = sum + bias[n] at pixel p, channel n:
//   mode 0: d[p*ds + n] = v < 0 ? scale v : v            (growth conv + LeakyReLU(0.2); scale 0: ReLU, InSPyReNet)
//   mode 1: o = scale v + r[p*rs + n]; if r2: o = scale2 o + r2[p*r2s + n]; d[p*ds + n] = o
//           (conv5 + the block's scaled residual, and the RRDB's scaled residual for the last block)
//   mode 2: d[p*ds + n] = v < 0 ? v r[n] : v              (conv + bias + per-channel PReLU, slopes r)
//   mode 3: d[p*ds + n] = v sigmoid(v)                    (conv + bias + SiLU, SPAN)
//   mode 4: d[p*ds + n] = (v + r[p*rs + n]) (sigmoid(v) - 0.5)   (SPAN's gated residual)
//   mode 5: mode 4 with v first held within the channel's caps r2[n] .. r2[K + n]   (SPAN's `stable`; NaN stays NaN)
//   d2 != null: the result is also stored to d2[p*d2s + n] (the next RRDB's input, kept for its residual)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

extern "C" struct EpiArgs {
    int mode;
    float scale, scale2;
    const __half* bias;
    __half* d;
    long long ds;
    const __half* r;
    long long rs;
    const __half* r2;
    long long r2s;
    __half* d2;
    long long d2s;
};
#include "fused_conv.h"

DEVICE void store(EpiArgs const& a, long long p, int n, int N, float (&v)[8]) {
    if (a.mode == 1) {
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] *= a.scale;
        add(v, at8(a.r + p * a.rs + n));
        if (a.r2) {
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] *= a.scale2;
            add(v, at8(a.r2 + p * a.r2s + n));
        }
    } else if (a.mode < 3) {
        float slope[8] = {};
        if (a.mode == 2) add(slope, at8(a.r + n));
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = v[k] < 0.f ? (a.mode ? slope[k] : a.scale) * v[k] : v[k];
    } else {
        float g[8];
        if (a.mode == 5) {
            float lo[8] = {}, hi[8] = {};
            add(lo, at8(a.r2 + n));
            add(hi, at8(a.r2 + N + n));
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = v[k] < lo[k] ? lo[k] : v[k] > hi[k] ? hi[k] : v[k];
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) g[k] = sigmoid(v[k]) - (a.mode > 3 ? .5f : 0.f);
        if (a.mode > 3) add(v, at8(a.r + p * a.rs + n));
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] *= g[k];
    }
    const uint4 y = pack(v);
    put8(a.d + p * a.ds + n, y);
    if (a.d2) put8(a.d2 + p * a.d2s + n, y);
}

// The highest mode of this build (builds before mode 5 do not export it).
extern "C" int sr_conv_modes() { return 5; }

// x: [N, H, W, >= C] fp16 with pixel stride xs; w: [K, 3, 3, C] packed; output [N, H, W, K] (3x3, padding 1, stride 1)
extern "C" int sr_conv3x3(int cfg, const void* x, long long xs, const void* w, int N, int H, int W, int C, int K,
                          const EpiArgs* e, void* stream) {
    Conv p = conv2d(x, w, N, H, W, C, K, 3, 3, 1, 1, 1, 1, e->bias);
    p.ldx = xs;
    return run_conv(cfg, p, *e, (cudaStream_t)stream);
}
