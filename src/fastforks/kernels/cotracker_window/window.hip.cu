// CoTracker3's windows for AMD GPUs: the correlation on the matrix instructions of RDNA 3 (`../hip/wmma.h`).
#include "window.cu"
#include "wmma.h"

// `correlate`, a wave for a window at a time; `turned` is the support as [N, 49, 128]. A lane has one support feature per tile of
// 16 and gets its correlations with all 64 pixels of the window, so that it interpolates them without shared memory.
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(32, 32))) void correlate_amd(const half* feature,
        const int64_t* frames, const float* coords, const half* turned, half* out, int t, int h, int w, int s, int64_t row_stride) {
    constexpr int TILES = 4;  // of 16 pixels, two columns of the window, and of 16 support features
    const int point = blockIdx.x, lane = threadIdx.x & 15, up = upper() ? 1 : 0;
    const Global support = (Global)turned + int64_t(point) * 49 * kD;
    for (int frame = blockIdx.y; frame < s; frame += gridDim.y) {
        const int64_t row = int64_t(point) * s + frame;
        const float cx = coords[2 * row], cy = coords[2 * row + 1], x0 = floorf(cx), y0 = floorf(cy);
        int64_t f = frames[row];
        f = f < 0 ? f + t : f;
        Global pixel[TILES];
#pragma unroll
        for (int i = 0; i < TILES; ++i) {
            const int x = 2 * i + (lane >> 3), y = lane & 7;
            const int sx = int(fminf(fmaxf(x0 + x - 3, 0.f), float(w - 1))), sy = int(fminf(fmaxf(y0 + y - 3, 0.f), float(h - 1)));
            pixel[i] = (Global)feature + ((f * h + sy) * w + sx) * kD;
        }
        Float8 acc[TILES][TILES];  // [support][pixels]
#pragma unroll
        for (int i = 0; i < TILES * TILES; ++i) acc[i / TILES][i % TILES] = Float8{};
        for (int c = 0; c < kD; c += 16) {
            Half16 a[TILES];
#pragma unroll
            for (int i = 0; i < TILES; ++i) a[i] = *(GLOBAL Aligned16*)(pixel[i] + c);
#pragma unroll
            for (int j = 0; j < TILES; ++j) {
                const Half16 b = *(GLOBAL Aligned16*)(support + min(j * 16 + lane, 48) * kD + c);
#pragma unroll
                for (int i = 0; i < TILES; ++i) acc[j][i] = multiply(a[i], b, acc[j][i]);
            }
        }
        const float fx = __half2float(__float2half(cx - x0)), fy = __half2float(__float2half(cy - y0));
        half* o = out + row * row_stride;
#pragma unroll
        for (int j = 0; j < TILES; ++j) {
            float v[64];  // rounded to fp16, as the products that `interpolate` takes
#pragma unroll
            for (int i = 0; i < TILES; ++i) {
                Half8 own;
#pragma unroll
                for (int e = 0; e < 8; ++e) own[e] = (_Float16)acc[j][i][e];
                const Half16 both = all(own);
#pragma unroll
                for (int r = 0; r < 16; ++r) v[i * 16 + r] = (float)both[r];
            }
            const int n = j * 16 + lane;
#pragma unroll
            for (int x = 0; x < 4; ++x) {  // the lower lanes write the columns 0 to 3, the upper ones 4 to 6
                float edge[2][7];  // the vertical mixtures of two columns, rounded to half as by torch.lerp
#pragma unroll
                for (int side = 0; side < 2; ++side)
#pragma unroll
                    for (int y = 0; y < 7; ++y) {
                        const int p = (x + side) * 8 + y, q = min(p + 32, 62);
                        edge[side][y] = __half2float(__float2half(mix(in_upper(v[q], v[p]), in_upper(v[q + 1], v[p + 1]), fy)));
                    }
                const int column = x + 4 * up;
                if (n < 49 && column < 7)
#pragma unroll
                    for (int y = 0; y < 7; ++y) o[(column * 7 + y) * 49 + n] = __float2half(mix(edge[0][y], edge[1][y], fx));
            }
        }
    }
}
