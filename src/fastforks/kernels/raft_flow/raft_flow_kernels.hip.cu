// `raft_flow_kernels.cu` for AMD GPUs: the same kernels, but the correlation tile multiplies with RDNA 3's matrix instructions
// (`../hip/wmma.h`). A wave takes all 32 queries and 32 positions and reads their rows straight from global memory: the block's waves
// share the queries in their compute unit's cache, so that nothing is copied to shared memory first.
#define corr_tile_c256_r4 nvidia_corr_tile_c256_r4
#define corr_tile_c384_r4 nvidia_corr_tile_c384_r4
#define corr_tile_c1024_r4 nvidia_corr_tile_c1024_r4
#define corr_tile_c128_r3 nvidia_corr_tile_c128_r3
#define corr_tile_c128_r4_l1 nvidia_corr_tile_c128_r4_l1
#define corr_tile_c256_r4_l1 nvidia_corr_tile_c256_r4_l1
#include "raft_flow_kernels.cu"
#undef corr_tile_c256_r4
#undef corr_tile_c384_r4
#undef corr_tile_c1024_r4
#undef corr_tile_c128_r3
#undef corr_tile_c128_r4_l1
#undef corr_tile_c256_r4_l1
#undef CORR_TILE4
#undef CORR_TILE1
#include "wmma.h"

template <int C, int R, int L>
__device__ __forceinline__ void corr_tile_amd(const __half* __restrict__ f1, const __half* __restrict__ l0,
                                             const __half* __restrict__ l1, const __half* __restrict__ l2,
                                             const __half* __restrict__ l3, int h0, int w0,
                                             const float* __restrict__ coords, __half* __restrict__ out, int ostride,
                                             float scale) {
    constexpr int TW = 8, TP = 32, S = 2 * R + 2, SIDE = 2 * R + 1, NC = (S * S + 31) / 32, NMAX = CORR_TILE_N;
    static_assert(C % 16 == 0, "channels");
    static_assert(TP * NMAX * 4 <= CORR_TILE_SMEM && 8 * NC * 32 * 4 <= CORR_TILE_SMEM, "shared memory");
    extern __shared__ __align__(16) unsigned char corr_smem[];
    float* D = reinterpret_cast<float*>(corr_smem);  // [TP][NMAX] dot products
    __shared__ int px0[TP], py0[TP], box[4];
    __shared__ float pwx[TP], pwy[TP];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const int tx0 = blockIdx.x * TW, ty0 = blockIdx.y * (TP / TW);
    const __half* lv[4] = {l0, l1, l2, l3};
#pragma unroll 1
    for (int l = 0; l < L; ++l) {
        const int hl = h0 >> l, wl = w0 >> l;
        if (wid == 0) {
            const int y = ty0 + lane / TW, x = tx0 + lane % TW;
            const bool valid = y < h0 && x < w0;
            int x0 = 0, y0 = 0;
            if (valid) {
                const long long p = (long long)y * w0 + x;
                const float inv = 1.f / (float)(1 << l);
                const float cx = coords[2 * p] * inv, cy = coords[2 * p + 1] * inv;
                const float fx = floorf(cx), fy = floorf(cy);
                x0 = (int)fx - R, y0 = (int)fy - R;
                px0[lane] = x0, py0[lane] = y0, pwx[lane] = cx - fx, pwy[lane] = cy - fy;
            }
            int mnx = valid ? x0 : INT_MAX, mny = valid ? y0 : INT_MAX;
            int mxx = valid ? x0 : INT_MIN, mxy = valid ? y0 : INT_MIN;
#pragma unroll
            for (int s = 16; s >= 1; s >>= 1) {
                mnx = min(mnx, __shfl_xor_sync(0xffffffffu, mnx, s));
                mny = min(mny, __shfl_xor_sync(0xffffffffu, mny, s));
                mxx = max(mxx, __shfl_xor_sync(0xffffffffu, mxx, s));
                mxy = max(mxy, __shfl_xor_sync(0xffffffffu, mxy, s));
            }
            if (lane == 0) {
                const long long bw = (long long)mxx - mnx + S, bh = (long long)mxy - mny + S;
                box[0] = mnx, box[1] = mny;
                // row chunks of at most NMAX positions, overlapping by one row (bilinear pairs); 0: one warp per pixel
                box[2] = 2 * bw <= NMAX && bw * bh <= CORR_TILE_MAX ? (int)bw : 0;
                box[3] = (int)min(bh, (long long)CORR_TILE_MAX);
            }
        }
        __syncthreads();
        const int bx = box[0], by = box[1], bw = box[2], bh = box[3];
        const int rows = bw ? min(bh, NMAX / max(bw, 1)) : 0, step = rows - 1;
#pragma unroll 1
        for (int r0 = 0; bw && r0 < bh - 1; r0 += step) {
            const int last = r0 + step >= bh - 1, cy = by + r0, np = bw * min(rows, bh - r0);
            if (wid * 32 < np) {  // wave w: positions [32 w, 32 w + 32) against the 32 queries
                Global q[2], p[2];
                int step_q[2], step_p[2];
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    const int t = m * 16 + (lane & 15), y = ty0 + t / TW, x = tx0 + t % TW;
                    const int n = wid * 32 + t, gx = bx + n % bw, gy = cy + n / bw;
                    const bool in = y < h0 && x < w0, hit = n < np && gx >= 0 && gx < wl && gy >= 0 && gy < hl;
                    q[m] = in ? (Global)f1 + ((long long)y * w0 + x) * C : (Global)(const __half*)zeros;
                    p[m] = hit ? (Global)lv[l] + ((long long)gy * wl + gx) * C : (Global)(const __half*)zeros;
                    step_q[m] = in ? 16 : 0, step_p[m] = hit ? 16 : 0;
                }
                Float8 acc[2][2] = {};
#pragma unroll 1
                for (int c = 0; c < C; c += 16) {
                    Half16 a[2], b[2];
#pragma unroll
                    for (int m = 0; m < 2; ++m) a[m] = load(p[m], false), p[m] += step_p[m];
#pragma unroll
                    for (int m = 0; m < 2; ++m) b[m] = load(q[m], false), q[m] += step_q[m];
#pragma unroll
                    for (int m = 0; m < 2; ++m)
#pragma unroll
                        for (int n = 0; n < 2; ++n) acc[m][n] = multiply(a[n], b[m], acc[m][n]);
                }
#pragma unroll
                for (int m = 0; m < 2; ++m)
#pragma unroll
                    for (int n = 0; n < 2; ++n)
#pragma unroll
                        for (int e = 0; e < 8; ++e)
                            D[(m * 16 + (lane & 15)) * NMAX + wid * 32 + n * 16 + 2 * e + (lane >> 4)] = acc[m][n][e] * scale;
            }
            __syncthreads();
            for (int e = tid; e < TP * SIDE * SIDE; e += 256) {
                const int t = e / (SIDE * SIDE), r = e % (SIDE * SIDE), i = r / SIDE, j = r % SIDE;
                const int y = ty0 + t / TW, x = tx0 + t % TW, rr = py0[t] - by + j;
                if (y >= h0 || x >= w0 || rr < r0 || (!last && rr >= r0 + step)) continue;  // its rows' chunk
                const float* q = D + t * NMAX + (rr - r0) * bw + (px0[t] - bx + i);
                const float wx = pwx[t], wy = pwy[t];
                const float v = (1.f - wy) * ((1.f - wx) * q[0] + wx * q[1]) + wy * ((1.f - wx) * q[bw] + wx * q[bw + 1]);
                out[((long long)y * w0 + x) * ostride + l * SIDE * SIDE + r] = __float2half(v);
            }
            __syncthreads();  // the next chunk writes D
        }
        if (!bw) {
            float* d = reinterpret_cast<float*>(corr_smem) + wid * NC * 32;
            const float inv = 1.f / (float)(1 << l);
#pragma unroll 1
            for (int t = wid; t < TP; t += 8) {
                const int y = ty0 + t / TW, x = tx0 + t % TW;
                if (y >= h0 || x >= w0) continue;  // whole warps
                const long long p = (long long)y * w0 + x;
                float a[C / 32];
                corr_query<C>(f1, p, scale, a);
                corr_level_warp<C, R>(a, lv[l], hl, wl, coords[2 * p] * inv, coords[2 * p + 1] * inv, d,
                                      out + p * ostride + l * SIDE * SIDE);
            }
        }
        __syncthreads();  // px0 / box / shared memory are rewritten by the next level
    }
    for (int e = tid; e < TP * (ostride - L * SIDE * SIDE); e += 256) {
        const int t = e / (ostride - L * SIDE * SIDE), y = ty0 + t / TW, x = tx0 + t % TW;
        if (y < h0 && x < w0) out[((long long)y * w0 + x) * ostride + L * SIDE * SIDE + e % (ostride - L * SIDE * SIDE)] = __float2half(0.f);
    }
}

// Grid (ceil(w0 / 8), ceil(h0 / 4)), 256 threads, CORR_TILE_SMEM bytes of dynamic shared memory. Four levels: radius 4 (324
// channels) with C = 256 (raft-large, SEA-RAFT, MemFlow), 384 (FlowSeek) and 1024 (MEMFOF), radius 3 (196) with 128 (raft-small).
#define CORR_TILE4(C, R)                                                                                               \
    extern "C" __global__ void __launch_bounds__(256, 2) corr_tile_c##C##_r##R(                                        \
        const __half* f1, const __half* l0, const __half* l1, const __half* l2, const __half* l3, int h0, int w0,      \
        const float* coords, __half* out, int ostride, float scale) {                                                  \
        corr_tile_amd<C, R, 4>(f1, l0, l1, l2, l3, h0, w0, coords, out, ostride, scale);                               \
    }
CORR_TILE4(256, 4)
CORR_TILE4(384, 4)
CORR_TILE4(1024, 4)
CORR_TILE4(128, 3)
// One level, radius 4 (81 channels); f1 is the query image's features, l0 the other image's. C = 128: NeuFlow v2 and
// MegaFlow, 256: FlowFormer.
#define CORR_TILE1(C)                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256, 2) corr_tile_c##C##_r4_l1(                                       \
        const __half* f1, const __half* l0, int h0, int w0, const float* coords, __half* out, int ostride,             \
        float scale) {                                                                                                 \
        corr_tile_amd<C, 4, 1>(f1, l0, l0, l0, l0, h0, w0, coords, out, ostride, scale);                               \
    }
CORR_TILE1(128)
CORR_TILE1(256)
