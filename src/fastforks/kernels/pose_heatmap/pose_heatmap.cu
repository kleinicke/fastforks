#include <cuda_fp16.h>
#include <stdint.h>

// Sapiens2 pose crops: the UDP warp's separable taps (`n` = 2 bilinear or 4 bicubic) of the rounded RGB pixels
// [3, ih * iw], as the portable loop sums them (float32: tap weight = row weight x column weight, each times its
// in-image flag, products summed row by row without FMA), rounded and clamped to 0..255. x0 / wx: [S, w] / [n, S, w]
// first column and weights of the S selected crops (y0 / wy the same for rows); crop s goes to out[sel[s]].
extern "C" __global__ void udp_gather(const float* px, const long long* x0, const float* wx, const long long* y0,
        const float* wy, const long long* sel, float* out, int n, int ih, int iw, int h, int w, int crops,
        long long total) {
    long long plane = (long long)ih * iw;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {
        int x = int(i % w);
        long long t = i / w;
        int y = int(t % h), s = int(t / h);
        long long xs = x0[(long long)s * w + x], ys = y0[(long long)s * h + y];
        float a0 = 0.f, a1 = 0.f, a2 = 0.f;
        for (int ky = 0; ky < n; ++ky) {
            long long yy = ys + ky;
            long long row = (yy < 0 ? 0 : yy >= ih ? ih - 1 : yy) * iw;
            float wr = __fmul_rn(wy[((long long)ky * crops + s) * h + y], (yy >= 0 && yy < ih) ? 1.f : 0.f);
            for (int kx = 0; kx < n; ++kx) {
                long long xx = xs + kx;
                float wc = __fmul_rn(wx[((long long)kx * crops + s) * w + x], (xx >= 0 && xx < iw) ? 1.f : 0.f);
                float wt = __fmul_rn(wr, wc);
                long long q = row + (xx < 0 ? 0 : xx >= iw ? iw - 1 : xx);
                a0 = __fadd_rn(a0, __fmul_rn(px[q], wt));
                a1 = __fadd_rn(a1, __fmul_rn(px[plane + q], wt));
                a2 = __fadd_rn(a2, __fmul_rn(px[2 * plane + q], wt));
            }
        }
        long long o = ((sel[s] * 3) * h + y) * (long long)w + x, c = (long long)h * w;
        out[o] = fminf(fmaxf(rintf(a0), 0.f), 255.f);
        out[o + c] = fminf(fmaxf(rintf(a1), 0.f), 255.f);
        out[o + 2 * c] = fminf(fmaxf(rintf(a2), 0.f), 255.f);
    }
}

// Sapiens2 pose heatmap decoding (UDPHeatmap / DARK-UDP inputs) of `[P, K, h, w]` maps with any strides: per map the
// maximum and its first flat index, the maximum of the 11 x 11 separable Gaussian blur (rows, then columns, zero
// border) and the blurred values at the 7 points DARK reads around the maximum (edge-clamped). One block per person
// and 4 maps, one thread per column: rows stream through shared memory, the row-blurred values of the last 11 rows
// stay in registers.
constexpr int HM_R = 5, HM_TAPS = 11, HM_MAPS = 4;
__device__ __forceinline__ float hm_val(const half* p) { return __half2float(*p); }
__device__ __forceinline__ float hm_val(const float* p) { return *p; }

template <typename T>
__device__ float blurred_at(const T* m, long long sy, long long sx, int h, int w, const float* g, int y, int x) {
    float b = 0.f;
    for (int i = 0; i < HM_TAPS; ++i) {
        int yy = y + i - HM_R;
        float r = 0.f;
        if (yy >= 0 && yy < h) {
            for (int c = 0; c < HM_TAPS; ++c) {
                int xx = x + c - HM_R;
                r = fmaf(g[c], (xx >= 0 && xx < w) ? hm_val(m + yy * sy + xx * sx) : 0.f, r);
            }
        }
        b = fmaf(g[i], r, b);
    }
    return b;
}

template <typename T>
__device__ void heat_decode(const T* hm, long long sp, long long sk, long long sy, long long sx, int k, int h, int w,
        const float* gw, float* score, int* index, float* peak, float* near) {
    extern __shared__ float rows[];  // [HM_MAPS][w + 2 HM_R]
    __shared__ float red_v[HM_MAPS][32], red_m[HM_MAPS][32];
    __shared__ int red_i[HM_MAPS][32];
    int p = blockIdx.y, k0 = blockIdx.x * HM_MAPS, x = threadIdx.x, ws = w + 2 * HM_R;
    int lane = x & 31, warp = x >> 5, warps = (blockDim.x + 31) >> 5;
    float g[HM_TAPS];
#pragma unroll
    for (int i = 0; i < HM_TAPS; ++i) g[i] = gw[i];
    for (int i = x; i < HM_MAPS * ws; i += blockDim.x) rows[i] = 0.f;
    float ring[HM_MAPS][HM_TAPS], best[HM_MAPS], bmax[HM_MAPS];
    int bidx[HM_MAPS];
#pragma unroll
    for (int j = 0; j < HM_MAPS; ++j) {
        best[j] = -INFINITY;
        bmax[j] = -INFINITY;
        bidx[j] = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < HM_TAPS; ++i) ring[j][i] = 0.f;
    }
    const T* base = hm + p * sp;
    __syncthreads();
    for (int yy = 0; yy < h + HM_R; ++yy) {
        if (yy < h && x < w) {
#pragma unroll
            for (int j = 0; j < HM_MAPS; ++j) {
                if (k0 + j < k) {
                    float v = hm_val(base + (k0 + j) * sk + yy * sy + x * sx);
                    rows[j * ws + HM_R + x] = v;
                    if (v > best[j]) {  // rows ascend: the first maximum of this column
                        best[j] = v;
                        bidx[j] = yy * w + x;
                    }
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < HM_MAPS; ++j) {
            float r = 0.f;
            if (yy < h && x < w) {
#pragma unroll
                for (int i = 0; i < HM_TAPS; ++i) r = fmaf(g[i], rows[j * ws + x + i], r);
            }
#pragma unroll
            for (int i = 0; i < HM_TAPS - 1; ++i) ring[j][i] = ring[j][i + 1];
            ring[j][HM_TAPS - 1] = r;
        }
        __syncthreads();
        if (yy >= HM_R && x < w) {
#pragma unroll
            for (int j = 0; j < HM_MAPS; ++j) {
                float b = 0.f;
#pragma unroll
                for (int i = 0; i < HM_TAPS; ++i) b = fmaf(g[i], ring[j][i], b);
                bmax[j] = fmaxf(bmax[j], b);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < HM_MAPS; ++j) {
        float v = best[j], m = bmax[j];
        int id = bidx[j];
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, v, o), om = __shfl_down_sync(0xffffffffu, m, o);
            int oi = __shfl_down_sync(0xffffffffu, id, o);
            if (ov > v || (ov == v && oi < id)) {
                v = ov;
                id = oi;
            }
            m = fmaxf(m, om);
        }
        if (lane == 0) {
            red_v[j][warp] = v;
            red_i[j][warp] = id;
            red_m[j][warp] = m;
        }
    }
    __syncthreads();
    if (x < HM_MAPS) {
        float v = red_v[x][0], m = red_m[x][0];
        int id = red_i[x][0];
        for (int q = 1; q < warps; ++q) {
            if (red_v[x][q] > v || (red_v[x][q] == v && red_i[x][q] < id)) {
                v = red_v[x][q];
                id = red_i[x][q];
            }
            m = fmaxf(m, red_m[x][q]);
        }
        red_v[x][0] = v;
        red_i[x][0] = id;
        red_m[x][0] = m;
        if (k0 + x < k) {
            long long o = (long long)p * k + k0 + x;
            score[o] = v;
            index[o] = id;
            peak[o] = m;
        }
    }
    __syncthreads();
    if (x < HM_MAPS * 7) {
        const int dx[7] = {0, 1, -1, 0, 0, 1, -1}, dy[7] = {0, 0, 0, 1, -1, 1, -1};  // DARK's points
        int j = x / 7, q = x % 7;
        if (k0 + j < k) {
            int id = red_i[j][0], cx = id % w + dx[q], cy = id / w + dy[q];
            cx = cx < 0 ? 0 : cx >= w ? w - 1 : cx;
            cy = cy < 0 ? 0 : cy >= h ? h - 1 : cy;
            near[((long long)p * k + k0 + j) * 7 + q] = blurred_at(base + (k0 + j) * sk, sy, sx, h, w, g, cy, cx);
        }
    }
}

extern "C" __global__ void heat_decode_h(const half* hm, long long sp, long long sk, long long sy, long long sx, int k,
        int h, int w, const float* g, float* score, int* index, float* peak, float* near) {
    heat_decode(hm, sp, sk, sy, sx, k, h, w, g, score, index, peak, near);
}

extern "C" __global__ void heat_decode_f(const float* hm, long long sp, long long sk, long long sy, long long sx, int k,
        int h, int w, const float* g, float* score, int* index, float* peak, float* near) {
    heat_decode(hm, sp, sk, sy, sx, k, h, w, g, score, index, peak, near);
}
