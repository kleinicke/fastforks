// `swin_attn.cu` for AMD GPUs, on the matrix instructions of RDNA 3 (`../hip/attention.h`). A wave has 48 of a window's 144
// queries, so a block has three waves; nothing is copied to shared memory.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "attention.h"

constexpr int WS = 12, N = WS * WS, D = 32, MM = 3, THREADS = N / (MM * 16) * 32;

// The relative position bias of one query, and -inf for the keys of another region (see swin_attn.cu).
struct Region {
    Global row;
    int mine, tr, tc;
    bool lr, lc;
    DEVICE int label(int t) const { return 3 * (lr && t >= tr) + (lc && t % WS >= tc); }
    DEVICE void add(float (&s)[8], int key, int) const {
        const Half16 v = load(row + key, false);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            s[e] += in_upper((float)v[2 * e + 1], (float)v[2 * e]) * LOG2E;
            if ((lr || lc) && label(key + 2 * e + (upper() ? 1 : 0)) != mine) s[e] = -INFINITY;
        }
    }
};

// Token t of a window at base + at(t) * st; MAP: the tokens lie in image order, and those of the padding have `pad`'s values.
template <bool MAP>
struct Window {
    static constexpr bool BIAS = true;
    Global q, k, v, pad, table;
    __half* o;
    int st, w, nWw, nWh, shift, H, W;
    DEVICE int at(int t) const {
        if (!MAP) return t;
        int y = w / nWw * WS + t / WS + shift, x = w % nWw * WS + t % WS + shift;
        if (y >= nWh * WS) y -= nWh * WS;
        if (x >= nWw * WS) x -= nWw * WS;
        return y < H && x < W ? y * W + x : -1;
    }
    DEVICE Global row(Global from, int part, int t) const {
        const int i = at(t);
        return i < 0 ? pad + part * (int)gridDim.x * D : from + (int64_t)i * st;
    }
    DEVICE Global query(int t) const { return row(q, 0, t); }
    DEVICE Global key(int t) const { return row(k, 1, t); }
    DEVICE Global value(int t) const { return row(v, 2, t); }
    DEVICE __half* out(int t) const {
        const int i = at(t);
        return i < 0 ? nullptr : o + (int64_t)i * gridDim.x * D;
    }
    DEVICE Region bias(int t) const {
        Region r{table + t * N, 0, (WS - shift) * WS, WS - shift, shift > 0 && w / nWw == nWh - 1, shift > 0 && w % nWw == nWw - 1};
        r.mine = r.label(t);
        return r;
    }
};

template <bool MAP>
DEVICE void swin(const __half* q, const __half* k, const __half* v, __half* o, const __half* bias, int64_t sw, int st, int sh,
                 int nW, int nWw, int shift, float scale_log2, const __half* pad, int H, int W) {
    const int h = blockIdx.x, bw = blockIdx.y;
    const int64_t base = (int64_t)(MAP ? bw / nW : bw) * sw + (int64_t)h * sh;
    const int64_t to = (int64_t)(MAP ? bw / nW * (int64_t)H * W : (int64_t)bw * N) * gridDim.x * D + h * D;
    const Window<MAP> rows{(Global)q + base, (Global)k + base, (Global)v + base, (Global)pad + h * D, (Global)bias + (int64_t)h * N * N,
                           o + to, st, bw % nW, nWw, nW / nWw, shift, H, W};
    attention<D, MM, Window<MAP>, 1>(rows, (threadIdx.x >> 5) * 16 * MM, N, N, scale_log2);
}

#define KERNEL extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(THREADS, THREADS))) void
KERNEL swin_attn_w12_k6(const __half* q, const __half* k, const __half* v, __half* o, const __half* bias, long long sw, int st, int sh,
                        int nW, int nWw, int shift, float scale_log2) {
    swin<false>(q, k, v, o, bias, sw, st, sh, nW, nWw, shift, scale_log2, nullptr, 0, 0);
}
KERNEL swin_attn_map_w12_k6(const __half* qkv, __half* o, const __half* bias, const __half* pad, int H, int W, int shift,
                            float scale_log2) {
    const int C = gridDim.x * D, nWw = (W + WS - 1) / WS;
    swin<true>(qkv, qkv + C, qkv + 2 * C, o, bias, (int64_t)H * W * 3 * C, 3 * C, D, (H + WS - 1) / WS * nWw, nWw, shift, scale_log2, pad,
               H, W);
}
