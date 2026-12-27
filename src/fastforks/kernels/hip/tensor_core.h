// `../tensor_core.h` for AMD GPUs: NVIDIA's 16 x 8 x 16 products, loads and copies on what RDNA 3 has. The matrix instructions
// (`wmma.h`) take other tiles in another order, so a product is 32 dot products of pairs per lane, a quarter to a third as fast.
// A kernel that matters gets its own code; the others run from the same source with this. tools/build_hip_kernels.py turns the
// kernels' `ldmatrix` statements into calls of `load_tiles` below.
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

#include "wmma.h"

inline int smem_limit() { return 64 * 1024; }
constexpr int LATE = 0;
constexpr int MMA_ADDS = 1;

template <class T>
DEVICE SHARED T* at_shared(uint32_t p) { return (SHARED T*)(uintptr_t)p; }

// The x1, x2 and x4 forms: lane 8 m + r has the address of row r of the 8 x 8 matrix m. Lane 4 r + i gets its elements 2 i and
// 2 i + 1, of the transposed matrix with `Trans`.
template <bool Trans, class... Out>
DEVICE void load_tiles(uint32_t at, Out&... out) {
    const int lane = threadIdx.x & 31, r = lane >> 2, i = lane & 3;
    int m = 0;
    auto one = [&](uint32_t& v) {
        if constexpr (Trans) {
            const uint32_t a = __shfl(at, 8 * m + 2 * i), b = __shfl(at, 8 * m + 2 * i + 1);
            v = *at_shared<uint16_t>(a + 2 * r) | (uint32_t)*at_shared<uint16_t>(b + 2 * r) << 16;
        } else {
            v = *at_shared<uint32_t>((uint32_t)__shfl(at, 8 * m + r) + 4 * i);
        }
        ++m;
    };
    (one(out), ...);
}

// D += A B: A 16 x 16, B 16 x 8 float16 values. Lane 4 r + i has of A's rows r and r + 8 the columns 2 i, 2 i + 1 (a[0], a[1]) and
// 2 i + 8, 2 i + 9 (a[2], a[3]), of B's column r the rows 2 i, 2 i + 1 (b0) and 2 i + 8, 2 i + 9 (b1), of D's rows r and r + 8 the
// columns 2 i, 2 i + 1.
template <int J>  // the value of lane J of these four
DEVICE uint32_t of_four(uint32_t v) {
    return __builtin_amdgcn_mov_dpp8(v, J * 01111u | (4 + J) * 011110000u);  // 3 bits per lane: which of the 8 it takes
}
DEVICE void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    const int i = threadIdx.x & 3;
    const uint32_t lo[8] = {of_four<0>(a[0]), of_four<1>(a[0]), of_four<2>(a[0]), of_four<3>(a[0]),
                            of_four<0>(a[2]), of_four<1>(a[2]), of_four<2>(a[2]), of_four<3>(a[2])};
    const uint32_t hi[8] = {of_four<0>(a[1]), of_four<1>(a[1]), of_four<2>(a[1]), of_four<3>(a[1]),
                            of_four<0>(a[3]), of_four<1>(a[3]), of_four<2>(a[3]), of_four<3>(a[3])};
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t b = __shfl(k < 4 ? b0 : b1, 4 * (2 * i + c) + k % 4);
            typedef _Float16 Pair __attribute__((ext_vector_type(2)));
            const Pair v = __builtin_bit_cast(Pair, b);
            d[c] = __builtin_amdgcn_fdot2(__builtin_bit_cast(Pair, lo[k]), v, d[c], false);
            d[2 + c] = __builtin_amdgcn_fdot2(__builtin_bit_cast(Pair, hi[k]), v, d[2 + c], false);
        }
}
DEVICE void mma16816(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {  // D in float16, two in a register
    float v[4];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const __half2 h = __builtin_bit_cast(__half2, d[r]);
        v[2 * r] = __half2float(__low2half(h)), v[2 * r + 1] = __half2float(__high2half(h));
    }
    mma16816(v, a, b0, b1);
#pragma unroll
    for (int r = 0; r < 2; ++r) d[r] = __builtin_bit_cast(uint32_t, __floats2half2_rn(v[2 * r], v[2 * r + 1]));
}

// To shared memory, zeros if `bytes` is 0. At once: NVIDIA's copies arrive by `cp_wait`, always before a barrier.
template <int BYTES>
DEVICE void load_store(uint32_t to, const void* from, int bytes) {
    typedef uint32_t Words __attribute__((vector_size(BYTES), aligned(4)));
    Words v = {};
    if (bytes) v = *(GLOBAL Words*)from;
    *at_shared<Words>(to) = v;
}
template <>
DEVICE void load_store<4>(uint32_t to, const void* from, int bytes) {
    *at_shared<uint32_t>(to) = bytes ? *(GLOBAL uint32_t*)from : 0u;
}
#define CP_ASYNC(HOW, BYTES, to, from, bytes) load_store<BYTES>(to, from, bytes)
#define CP_LATE(late, n)
#define CP_ASYNC_LATE(HOW, late, to, from, bytes) load_store<16>(to, from, bytes)
#define CP_ASYNC_L1(l1, late, to, from, bytes) load_store<16>(to, from, bytes)
#define CP_GROUP(...)

DEVICE void cp16(uint32_t to, const void* from, bool ok) { load_store<16>(to, from, ok); }
DEVICE void cp16(uint32_t to, const void* from) { load_store<16>(to, from, 1); }
DEVICE void cp16(void* to, const void* from, bool ok) { cp16(__cvta_generic_to_shared(to), from, ok); }
DEVICE void cp16_line(uint32_t to, const void* from, bool ok) { cp16(to, from, ok); }
DEVICE void cp8(uint32_t to, const void* from, bool ok) { load_store<8>(to, from, ok); }
DEVICE void cp4(void* to, const void* from, bool ok) { load_store<4>(__cvta_generic_to_shared(to), from, ok); }
DEVICE void cp_commit() {}
template <int N>
DEVICE void cp_wait() {}
DEVICE void cp_wait_all() {}
DEVICE uint32_t warp_or(uint32_t v) { return __reduce_or_sync(0xffffffffu, v); }
