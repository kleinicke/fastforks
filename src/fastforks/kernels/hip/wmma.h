// The matrix instructions of RDNA 3 and 4 (WMMA) and what brings their operands and results into the order of our tensors.
//
// D = A B + C of 16 x 16 tiles, by a wave of 32 lanes: `multiply(a, b, c)` with a = row `lane & 15` of A and b = column
// `lane & 15` of B, 16 halfs each and the same in the lanes 0-15 and 16-31. c and the result: column `lane & 15`, of it the
// 8 rows 2 e + (lane >> 4).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

typedef _Float16 Half16 __attribute__((vector_size(32)));
typedef _Float16 Half8 __attribute__((vector_size(16)));
typedef float Float8 __attribute__((vector_size(32)));
typedef _Float16 Aligned8 __attribute__((vector_size(16), aligned(16)));
typedef _Float16 Aligned16 __attribute__((vector_size(32), aligned(16)));
#define DEVICE __device__ __forceinline__
#define GLOBAL const __attribute__((address_space(1)))  // known to the compiler: a pointer that may be to shared memory loads slower
#define SHARED __attribute__((address_space(3)))
typedef GLOBAL _Float16* Global;
// `__syncthreads` for what goes through shared memory only. That one also waits for all loads of global memory and empties the
// wave's cache; with this one the next loads run on during a product.
DEVICE void sync_shared() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
DEVICE uint32_t __cvta_generic_to_shared(const void* p) { return (uint32_t)(uintptr_t)(SHARED const char*)p; }

DEVICE Half16 load(Global p, bool half) {  // half: 8 values and 8 zeros
    if (!half) return *(GLOBAL Aligned16*)p;
    const Aligned8 v = *(GLOBAL Aligned8*)p;
    return __builtin_shufflevector(v, Aligned8{}, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}
__device__ __align__(16) const unsigned short zeros[16] = {};

DEVICE bool upper() { return threadIdx.x & 16; }
// `upper() ? a : b` by value. Of two variables, `?:` picks an address, which keeps them (and whole arrays) in memory.
template <class T>
DEVICE T in_upper(T a, T b) { return upper() ? a : b; }
DEVICE unsigned opposite(unsigned v) {  // the value of the lane 16 before or after
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
}
DEVICE float opposite(float v) { return __uint_as_float(opposite(__float_as_uint(v))); }

#ifdef __GFX12__
// RDNA 4: a lane gives 8 of the 16 values, the upper lanes the second half, and gets the rows 8 (lane >> 4) + e. The rows of A in the
// order 0 2 ... 14 1 3 ... 15 make them RDNA 3's rows 2 e + (lane >> 4), so all code around a product is the same.
DEVICE Half8 own_half(Half16 v) {
    return in_upper(__builtin_shufflevector(v, v, 8, 9, 10, 11, 12, 13, 14, 15), __builtin_shufflevector(v, v, 0, 1, 2, 3, 4, 5, 6, 7));
}
DEVICE Half8 own_rows(Half16 a) {
    typedef unsigned Uint4 __attribute__((vector_size(16)));
    Uint4 v = __builtin_bit_cast(Uint4, own_half(a));
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __builtin_amdgcn_permlane16(v[i], v[i], 0xeca86420u, 0xfdb97531u, false, false);
    return __builtin_bit_cast(Half8, v);
}
DEVICE Float8 multiply(Half16 a, Half16 b, Float8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(own_rows(a), own_half(b), c);
}
#elif defined(__GFX10__)
// RDNA 2 has no matrix instruction. Its dot product of 2 halfs takes one factor from another lane of the 16 in the same instruction:
// 8 rows x 8 pairs are 64 of them, as many as the products need. The upper lanes first take the rows of their neighbours: then
// lane 2 e has the row 2 e + (lane >> 4) in both halves. (In C the compiler moves each pair in an instruction of its own.)
template <int E>
DEVICE float dot_row(const unsigned (&a)[8], const unsigned (&b)[8], float sum) {
#pragma unroll
    for (int j = 0; j < 8; ++j)
        asm("v_dot2c_f32_f16_dpp %0, %1, %2 row_share:%3 row_mask:0xf bank_mask:0xf" : "+v"(sum) : "v"(a[j]), "v"(b[j]), "n"(2 * E));
    return sum;
}
DEVICE Float8 multiply(Half16 a, Half16 b, Float8 c) {
    typedef unsigned Uint8 __attribute__((vector_size(32)));
    const Uint8 rows = __builtin_bit_cast(Uint8, a), columns = __builtin_bit_cast(Uint8, b);
    unsigned x[8], y[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = in_upper<unsigned>(__builtin_amdgcn_update_dpp(0u, rows[j], 0x161, 15, 15, true), rows[j]), y[j] = columns[j];
    return Float8{dot_row<0>(x, y, c[0]), dot_row<1>(x, y, c[1]), dot_row<2>(x, y, c[2]), dot_row<3>(x, y, c[3]),
                  dot_row<4>(x, y, c[4]), dot_row<5>(x, y, c[5]), dot_row<6>(x, y, c[6]), dot_row<7>(x, y, c[7])};
}
#else
DEVICE Float8 multiply(Half16 a, Half16 b, Float8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }
#endif

// A result has every other row in a lane, the opposite lane the rest. 8 rows in a row each: 0-7, or 8-15 in the upper lanes.
DEVICE void eight(Float8 const& acc, float (&v)[8]) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float low = acc[e], high = acc[e + 4], keep = in_upper(high, low), got = opposite(in_upper(low, high));
        v[2 * e] = in_upper(got, keep);
        v[2 * e + 1] = in_upper(keep, got);
    }
}
// All 16 rows in both lanes, as the next product takes them.
DEVICE Half16 all(Half8 own) {
    typedef unsigned Uint4 __attribute__((vector_size(16)));
    Uint4 other = __builtin_bit_cast(Uint4, own);
#pragma unroll
    for (int i = 0; i < 4; ++i) other[i] = opposite(other[i]);
    const Half8 got = __builtin_bit_cast(Half8, other), even = in_upper(got, own), odd = in_upper(own, got);
    return __builtin_shufflevector(even, odd, 0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15);
}
// The same with the even rows first, 0 2 ... 14 1 3 ... 15: half the instructions. For sums over the rows, if the other factor has
// that order as well (`transpose_even_odd`).
DEVICE Half16 even_odd(Half8 own) {
    typedef unsigned Uint4 __attribute__((vector_size(16)));
    Uint4 other = __builtin_bit_cast(Uint4, own);
#pragma unroll
    for (int i = 0; i < 4; ++i) other[i] = opposite(other[i]);
    const Half8 got = __builtin_bit_cast(Half8, other), even = in_upper(got, own), odd = in_upper(own, got);
    return __builtin_shufflevector(even, odd, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}
// 16 values of a row, of which each lane computed its 8: the lower lanes 0-7, the upper ones 8-15.
DEVICE Half16 both(Half8 own) {
    typedef unsigned Uint4 __attribute__((vector_size(16)));
    Uint4 other = __builtin_bit_cast(Uint4, own);
#pragma unroll
    for (int i = 0; i < 4; ++i) other[i] = opposite(other[i]);
    const Half8 got = __builtin_bit_cast(Half8, other), low = in_upper(got, own), high = in_upper(own, got);
    return __builtin_shufflevector(low, high, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}
// The columns of a tile whose rows the lanes have: a product with the identity.
DEVICE Half8 own_columns(Half16 row) {
    Half16 one = {};
    const int lane = threadIdx.x & 15;
#pragma unroll
    for (int i = 0; i < 16; ++i) one[i] = i == lane ? (_Float16)1 : (_Float16)0;
#ifdef __GFX12__
    return __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(own_rows(row), own_half(one), Half8{});
#elif defined(__GFX10__)
    return __builtin_convertvector(multiply(row, one, Float8{}), Half8);
#else
    const Half16 v = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(row, one, Half16{}, false);
    return __builtin_shufflevector(v, v, 0, 2, 4, 6, 8, 10, 12, 14);
#endif
}
DEVICE Half16 transpose(Half16 row) { return all(own_columns(row)); }
DEVICE Half16 transpose_even_odd(Half16 row) { return even_odd(own_columns(row)); }
