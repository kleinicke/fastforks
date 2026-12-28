// Grounding DINO's kernels for AMD GPUs: the products of image <-> text attention on the matrix instructions of RDNA 3
// (`../hip/wmma.h`), a block a wave.
#include "gdino.cu"
#include "wmma.h"

#define KERNEL extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(32, 32))) void

// 16 values of a row, of which each lane computed its 8: the lower lanes 0-7, the upper ones 8-15.
DEVICE Half16 both(Half8 own) {
    typedef unsigned Uint4 __attribute__((vector_size(16)));
    Uint4 other = __builtin_bit_cast(Uint4, own);
#pragma unroll
    for (int i = 0; i < 4; ++i) other[i] = opposite(other[i]);
    const Half8 got = __builtin_bit_cast(Half8, other), low = in_upper(got, own), high = in_upper(own, got);
    return __builtin_shufflevector(low, high, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}

// `to_image` for 32 image tokens (one per lane & 15) and 128 channels. O^T = V^T P^T: turned [256, columns] has the values by
// channels, the columns rounded up to 16.
KERNEL to_image_amd(const Hf* s, const float* rows_log, const Hf* turned, const Hf* x, const Hf* bias, const Hf* pos, Hf* out,
                    Hf* moved, int rows, int cols, int heads) {
    constexpr int MM = 2, CT = 8;
    const int lane = threadIdx.x & 15, up = upper() ? 1 : 0, all_ = cols * heads, cells = all_ / 8, wide = (all_ + 15) / 16 * 16;
    const int c0 = blockIdx.y * CT * 16;
    Float8 acc[MM][CT];
    Global from[MM];
    const __attribute__((address_space(1))) float* log[MM];
#pragma unroll
    for (int m = 0; m < MM; ++m) {
        const int r = min(int(blockIdx.x) * MM * 16 + m * 16 + lane, rows - 1);
        from[m] = (Global)s + (int64_t)r * all_, log[m] = (const __attribute__((address_space(1))) float*)rows_log + r;
#pragma unroll
        for (int c = 0; c < CT; ++c) acc[m][c] = Float8{};
    }
    const Global v = (Global)turned + (int64_t)(c0 + lane) * wide;
    for (int k = 0; k < cells; k += 2) {
        const int cell = min(k + up, cells - 1);
        const bool in = k + up < cells;
        Half16 p[MM];
#pragma unroll
        for (int m = 0; m < MM; ++m) {
            const Aligned8 logits = *(GLOBAL Aligned8*)(from[m] + cell * 8);
            const float less = log[m][(int64_t)(cell / (cols / 8)) * rows];
            Half8 own;
#pragma unroll
            for (int e = 0; e < 8; ++e) own[e] = in ? (_Float16)exp2_(fmaf((float)logits[e], LOG2E, -less)) : (_Float16)0;
            p[m] = both(own);
        }
#pragma unroll
        for (int c = 0; c < CT; ++c) {
            const Half16 vt = *(GLOBAL Aligned16*)(v + (int64_t)c * 16 * wide + k * 8);
#pragma unroll
            for (int m = 0; m < MM; ++m) acc[m][c] = multiply(vt, p[m], acc[m][c]);
        }
    }
#pragma unroll
    for (int m = 0; m < MM; ++m) {
        const int r = blockIdx.x * MM * 16 + m * 16 + lane;
#pragma unroll
        for (int c = 0; c < CT; ++c) {
            const int at = c0 + c * 16 + 8 * up;
            float y[8];
            eight(acc[m][c], y);
            if (r >= rows) continue;
            const Aligned8 a = *(GLOBAL Aligned8*)((Global)x + (int64_t)r * D + at), b = *(GLOBAL Aligned8*)((Global)bias + at);
            const Aligned8 place = *(GLOBAL Aligned8*)((Global)pos + (int64_t)r * D + at);
            Half8 h;
#pragma unroll
            for (int e = 0; e < 8; ++e) h[e] = (_Float16)(y[e] + (float)b[e] + (float)a[e]);
            *(Aligned8*)(out + (int64_t)r * D + at) = h;
            *(Aligned8*)(moved + (int64_t)r * D + at) = h + place;
        }
    }
}

// `to_text` for 64 columns, 64 channels and one part of the image tokens. O^T = X^T P: tiles of both are transposed here.
KERNEL to_text_amd(const Hf* s, const float* columns_log, const Hf* x, float* means, int rows, int all_, int step) {
    constexpr int MM = 4, CT = 4;
    const int lane = threadIdx.x & 15, up = upper() ? 1 : 0, start = blockIdx.z * step, keys = min(step, rows - start);
    const int c0 = blockIdx.y * CT * 16, r0 = blockIdx.x * MM * 16, cells = all_ / 8;
    Float8 acc[MM][CT];
    float less[MM][8];
#pragma unroll
    for (int m = 0; m < MM; ++m) {
        const int cell = min(r0 / 8 + 2 * m + up, cells - 1);
#pragma unroll
        for (int e = 0; e < 8; ++e) less[m][e] = 8.f - columns_log[cell * 8 + e];  // times 256, as in `ToImage`
#pragma unroll
        for (int c = 0; c < CT; ++c) acc[m][c] = Float8{};
    }
    const Global logits = (Global)s + (int64_t)start * all_, tokens = (Global)x + (int64_t)start * D + c0;
    for (int k = 0; k < keys; k += 16) {
        const int row = min(k + lane, keys - 1);
        const bool in = k + lane < keys;
        Half16 p[MM];
#pragma unroll
        for (int m = 0; m < MM; ++m) {
            const Aligned8 v = *(GLOBAL Aligned8*)(logits + (int64_t)row * all_ + min(r0 / 8 + 2 * m + up, cells - 1) * 8);
            Half8 own;
#pragma unroll
            for (int e = 0; e < 8; ++e) own[e] = in ? (_Float16)exp2_(fmaf((float)v[e], LOG2E, less[m][e])) : (_Float16)0;
            p[m] = transpose(both(own));
        }
#pragma unroll
        for (int c = 0; c < CT; ++c) {
            const Half16 xt = transpose(*(GLOBAL Aligned16*)(tokens + (int64_t)row * D + c * 16));
#pragma unroll
            for (int m = 0; m < MM; ++m) acc[m][c] = multiply(xt, p[m], acc[m][c]);
        }
    }
    means += (int64_t)blockIdx.z * all_ * D;
#pragma unroll
    for (int m = 0; m < MM; ++m) {
        const int r = r0 + m * 16 + lane;
#pragma unroll
        for (int c = 0; c < CT; ++c) {
            float y[8];
            eight(acc[m][c], y);
            if (r < all_)
#pragma unroll
                for (int e = 0; e < 8; ++e) means[(int64_t)r * D + c0 + c * 16 + 8 * up + e] = y[e] / 256.f;
        }
    }
}
