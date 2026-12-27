// The matrix instructions of RDNA 3 (WMMA) and what brings their operands and results into the order of our tensors.
//
// D = A B + C of 16 x 16 tiles, by a wave of 32 lanes: `multiply(a, b, c)` with a = row `lane & 15` of A and b = column
// `lane & 15` of B, 16 halfs each and the same in the lanes 0-15 and 16-31. c and the result: column `lane & 15`, of it the
// 8 rows 2 e + (lane >> 4).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

typedef _Float16 Half16 __attribute__((vector_size(32)));
typedef _Float16 Half8 __attribute__((vector_size(16)));
typedef float Float8 __attribute__((vector_size(32)));
typedef _Float16 Aligned8 __attribute__((vector_size(16), aligned(16)));
typedef _Float16 Aligned16 __attribute__((vector_size(32), aligned(16)));
#define DEVICE __device__ __forceinline__
#define GLOBAL const __attribute__((address_space(1)))  // known to the compiler: a pointer that may be to shared memory loads slower
#define SHARED __attribute__((address_space(3)))
typedef GLOBAL _Float16* Global;

DEVICE Half16 load(Global p, bool half) {  // half: 8 values and 8 zeros
    if (!half) return *(GLOBAL Aligned16*)p;
    const Aligned8 v = *(GLOBAL Aligned8*)p;
    return __builtin_shufflevector(v, Aligned8{}, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}
__device__ __align__(16) const unsigned short zeros[16] = {};

DEVICE Float8 multiply(Half16 a, Half16 b, Float8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }

DEVICE bool upper() { return threadIdx.x & 16; }
DEVICE unsigned opposite(unsigned v) {  // the value of the lane 16 before or after
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
}
DEVICE float opposite(float v) { return __uint_as_float(opposite(__float_as_uint(v))); }

// A result has every other row in a lane, the opposite lane the rest. 8 rows in a row each: 0-7, or 8-15 in the upper lanes.
DEVICE void eight(Float8 const& acc, float (&v)[8]) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float keep = upper() ? acc[e + 4] : acc[e], got = opposite(upper() ? acc[e] : acc[e + 4]);
        v[2 * e] = upper() ? got : keep;
        v[2 * e + 1] = upper() ? keep : got;
    }
}
// All 16 rows in both lanes, as the next product takes them.
DEVICE Half16 all(Half8 own) {
    typedef unsigned Uint4 __attribute__((vector_size(16)));
    Uint4 other = __builtin_bit_cast(Uint4, own);
#pragma unroll
    for (int i = 0; i < 4; ++i) other[i] = opposite(other[i]);
    const Half8 got = __builtin_bit_cast(Half8, other), even = upper() ? got : own, odd = upper() ? own : got;
    return __builtin_shufflevector(even, odd, 0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15);
}
// The columns of a tile whose rows the lanes have: a product with the identity.
DEVICE Half16 transpose(Half16 row) {
    Half16 one = {};
    const int lane = threadIdx.x & 15;
#pragma unroll
    for (int i = 0; i < 16; ++i) one[i] = i == lane ? (_Float16)1 : (_Float16)0;
    const Half16 v = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(row, one, Half16{}, false);
    return all(__builtin_shufflevector(v, v, 0, 2, 4, 6, 8, 10, 12, 14));
}
