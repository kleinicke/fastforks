#include <cuda_fp16.h>
#include <stdint.h>

// CoTracker3's 8 x 8 border-clamped feature windows (`cotracker_corr.gather`, same output), 8 channels (16 bytes)
// per thread.
extern "C" __global__ void gather8(const half* feature, const int64_t* frames, const float* coords, half* out,
        float* fraction, int t, int h, int w, int channels, int64_t count) {
    const int c8 = channels / 8;
    for (int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x; i < count; i += int64_t(gridDim.x) * blockDim.x) {
        const int c = int(i % c8);
        const int64_t p = i / c8;
        const int y = int(p % 8), x = int((p / 8) % 8);
        const int64_t k = p / 64;
        const float cx = coords[2 * k], cy = coords[2 * k + 1];
        const float x0 = floorf(cx), y0 = floorf(cy);
        if (!(x || y || c)) {
            fraction[2 * k] = cx - x0;
            fraction[2 * k + 1] = cy - y0;
        }
        const int sx = int(fminf(fmaxf(x0 + x - 3, 0.f), float(w - 1)));
        const int sy = int(fminf(fmaxf(y0 + y - 3, 0.f), float(h - 1)));
        int64_t f = frames[k];
        f = f < 0 ? f + t : f;
        const uint4* src = reinterpret_cast<const uint4*>(feature + ((f * h + sy) * w + sx) * channels) + c;
        reinterpret_cast<uint4*>(out)[i] = __ldg(src);
    }
}

// One track point's correlation rows (`cotracker_corr` gather -> matmul with the support -> interpolate, in one
// pass): per frame the 8 x 8 x 128 window goes to shared memory, the 64 x 49 correlation runs on fp16 tensor cores
// with fp32 accumulation and is rounded to fp16 (as the matmul output), then the 7 x 7 bilinear resampling of
// `interpolate` writes the row. Block: 4 warps, one point, frames blockIdx.y, blockIdx.y + gridDim.y, ...
constexpr int kD = 128, kLd = kD + 8, kN = 56, kLc = kN + 2;

__device__ __forceinline__ uint32_t pair(const half* p) { return *reinterpret_cast<const uint32_t*>(p); }

__device__ float mix(float a, float b, float fraction) {
    float delta = b - a;
    return fraction < .5f ? fmaf(fraction, delta, a) : fmaf(-(1.f - fraction), delta, b);
}

extern "C" __global__ void __launch_bounds__(128) correlate(const half* feature, const int64_t* frames,
        const float* coords, const half* support, half* out, int t, int h, int w, int s, int64_t row_stride) {
    __shared__ __align__(16) half sb[kN * kLd];  // support, transposed: [49 (+ zero rows)][128]
    __shared__ __align__(16) half sa[64 * kLd];  // window [64][128]; reused as the correlation [64][kLc]
    const int point = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const half* sup = support + int64_t(point) * kD * 49;
    for (int i = tid; i < kN * kD; i += 128) {
        const int n = i % kN, k = i / kN;
        sb[n * kLd + k] = n < 49 ? sup[k * 49 + n] : __float2half(0.f);
    }
    for (int frame = blockIdx.y; frame < s; frame += gridDim.y) {
        const int64_t row = int64_t(point) * s + frame;
        const float cx = coords[2 * row], cy = coords[2 * row + 1];
        const float x0 = floorf(cx), y0 = floorf(cy);
        int64_t f = frames[row];
        f = f < 0 ? f + t : f;
        __syncthreads();  // the previous frame's correlation is consumed
        for (int i = tid; i < 64 * 16; i += 128) {
            const int c = i & 15, p = i >> 4, y = p & 7, x = p >> 3;
            const int sx = int(fminf(fmaxf(x0 + x - 3, 0.f), float(w - 1)));
            const int sy = int(fminf(fmaxf(y0 + y - 3, 0.f), float(h - 1)));
            const uint4* src = reinterpret_cast<const uint4*>(feature + ((f * h + sy) * w + sx) * kD) + c;
            *reinterpret_cast<uint4*>(sa + p * kLd + c * 8) = __ldg(src);
        }
        __syncthreads();
        float acc[7][4] = {};
        const int g = lane >> 2, q = (lane & 3) * 2, m = warp * 16;
#pragma unroll
        for (int k = 0; k < kD; k += 16) {
            const uint32_t a0 = pair(sa + (m + g) * kLd + k + q), a1 = pair(sa + (m + g + 8) * kLd + k + q);
            const uint32_t a2 = pair(sa + (m + g) * kLd + k + q + 8), a3 = pair(sa + (m + g + 8) * kLd + k + q + 8);
#pragma unroll
            for (int j = 0; j < 7; ++j) {
                const uint32_t b0 = pair(sb + (j * 8 + g) * kLd + k + q), b1 = pair(sb + (j * 8 + g) * kLd + k + q + 8);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                    "{%0,%1,%2,%3};"
                    : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();  // every warp read its window rows
        half* sc = sa;  // [64][kLc]
#pragma unroll
        for (int j = 0; j < 7; ++j) {
            sc[(m + g) * kLc + j * 8 + q] = __float2half_rn(acc[j][0]);
            sc[(m + g) * kLc + j * 8 + q + 1] = __float2half_rn(acc[j][1]);
            sc[(m + g + 8) * kLc + j * 8 + q] = __float2half_rn(acc[j][2]);
            sc[(m + g + 8) * kLc + j * 8 + q + 1] = __float2half_rn(acc[j][3]);
        }
        __syncthreads();
        const float fx = __half2float(__float2half(cx - x0)), fy = __half2float(__float2half(cy - y0));
        half* o = out + row * row_stride;
        for (int i = tid; i < 49 * 49; i += 128) {
            const int c = i % 49, offset = i / 49, x = offset / 7, y = offset % 7;
            const half* v = sc + (x * 8 + y) * kLc + c;
            // torch.lerp rounds each vertical mixture to half before the horizontal pass.
            const float a = __half2float(__float2half(mix(__half2float(v[0]), __half2float(v[kLc]), fy)));
            const float b = __half2float(__float2half(mix(__half2float(v[8 * kLc]), __half2float(v[9 * kLc]), fy)));
            o[i] = __float2half(mix(a, b, fx));
        }
    }
}
