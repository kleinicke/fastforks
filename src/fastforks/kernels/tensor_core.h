// The tensor-core step and the copies from global to shared memory, for all desktop cards. On sm_80 and newer each is one
// instruction. Turing (sm_75) has neither: there a step is two of half the depth (a[0], a[1], b0 hold columns 0-7 of A and rows
// 0-7 of B; a[2], a[3], b1 the rest) and a copy is a load and a store. `ldmatrix` is the same on both, but on Turing all 32
// threads need a valid address, also for .x1 and .x2.
#pragma once
#include <stdint.h>

// Host: the shared memory a block may ask for, 64 KB on Turing and 99 KB on newer cards
inline int smem_limit() {
    int d = 0, bytes = 0;
    const bool known = cudaGetDevice(&d) == cudaSuccess && cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, d) == cudaSuccess;
    return known && bytes < 99 * 1024 ? bytes : 99 * 1024;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
constexpr int LATE = 1;  // groups of copies that wait in registers, see `LateCopy`
constexpr int MMA_ADDS = 2;  // to D in a step, each rounds a float16 sum
template <int BYTES>
__device__ __forceinline__ void load_store(uint32_t to, const void* from, int bytes) {  // no branch: ptxas schedules within a block
    if (BYTES == 16)
        asm volatile("{ .reg .pred p; .reg .b32 r0, r1, r2, r3; setp.ne.s32 p, %2, 0; mov.b32 r0, 0; mov.b32 r1, 0; mov.b32 r2, 0; "
                     "mov.b32 r3, 0; @p ld.global.v4.b32 {r0, r1, r2, r3}, [%1]; st.shared.v4.b32 [%0], {r0, r1, r2, r3}; }"
                     ::"r"(to), "l"(from), "r"(bytes));
    else
#pragma unroll
        for (int i = 0; i < BYTES; i += 4)
            asm volatile("{ .reg .pred p; .reg .b32 r; setp.ne.s32 p, %2, 0; mov.b32 r, 0; @p ld.global.b32 r, [%1]; st.shared.b32 [%0], r; }"
                         ::"r"(to + i), "l"((const char*)from + i), "r"(bytes));
}
#define CP_ASYNC(HOW, BYTES, to, from, bytes) load_store<BYTES>(to, from, bytes)
// For a loop's copies: a warp would stop at the store until the load has finished, so the store waits in registers for the next copy
// with the same `LateCopy`. A copy arrives with the next group, the loop's last ones never (`cp_wait<1>` or more on newer cards).
struct LateCopy {
    uint32_t to = ~0u;
    uint4 v = {};
};
__device__ __forceinline__ void load_later(LateCopy& l, uint32_t to, const void* from, int bytes) {
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(l.to == ~0u ? to : l.to), "r"(l.v.x), "r"(l.v.y), "r"(l.v.z), "r"(l.v.w));
    asm volatile("{ .reg .pred p; setp.ne.s32 p, %5, 0; mov.b32 %0, 0; mov.b32 %1, 0; mov.b32 %2, 0; mov.b32 %3, 0; "
                 "@p ld.global.v4.b32 {%0, %1, %2, %3}, [%4]; }"
                 : "=&r"(l.v.x), "=&r"(l.v.y), "=&r"(l.v.z), "=&r"(l.v.w) : "l"(from), "r"(bytes));
    l.to = to;
}
#define CP_LATE(late, n) LateCopy late[n]
#define CP_ASYNC_LATE(HOW, late, to, from, bytes) load_later(late, to, from, bytes)
#define CP_ASYNC_L1(l1, late, to, from, bytes) load_later(late, to, from, bytes)
#define CP_GROUP(...)
#else
constexpr int LATE = 0;
constexpr int MMA_ADDS = 1;
#define CP_ASYNC(HOW, BYTES, to, from, bytes) \
    asm volatile("cp.async." HOW " [%0], [%1], " #BYTES ", %2;" ::"r"(to), "l"(from), "r"(bytes))
#define CP_LATE(late, n)
#define CP_ASYNC_LATE(HOW, late, to, from, bytes) CP_ASYNC(HOW, 16, to, from, bytes)
// a line of 128 bytes to the L2 cache, and through the L1 cache if l1
#define CP_ASYNC_L1(l1, late, to, from, bytes)                                                                       \
    asm volatile("{ .reg .pred p; setp.ne.s32 p, %3, 0; @p cp.async.ca.shared.global.L2::128B [%0], [%1], 16, %2; " \
                 "@!p cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2; }"                                     \
                 ::"r"(to), "l"(from), "r"(bytes), "r"((int)l1))
#define CP_GROUP(...) asm volatile("cp.async." __VA_ARGS__)
#endif

// D += A B: A 16 x 16, B 16 x 8 float16 values, sums in float32 or (two in a register) float16
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ < 800
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%8}, {%0,%1,%2,%3};"
                 "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%6,%7}, {%9}, {%0,%1,%2,%3};"
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
#endif
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ < 800
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%6}, {%0,%1};"
                 "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%4,%5}, {%7}, {%0,%1};"
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
#endif
                 : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// To shared memory by the `cp_wait` of the group that the next `cp_commit` closes; zeros if not ok
__device__ __forceinline__ void cp16(uint32_t to, const void* from, bool ok) { CP_ASYNC("cg.shared.global", 16, to, from, ok ? 16 : 0); }
__device__ __forceinline__ void cp16(uint32_t to, const void* from) {
#if __CUDA_ARCH__ < 800
    cp16(to, from, true);
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(to), "l"(from));
#endif
}
__device__ __forceinline__ void cp16(void* to, const void* from, bool ok) { cp16((uint32_t)__cvta_generic_to_shared(to), from, ok); }
__device__ __forceinline__ void cp16_line(uint32_t to, const void* from, bool ok) {  // brings 128 bytes to the L2 cache
    CP_ASYNC("cg.shared.global.L2::128B", 16, to, from, ok ? 16 : 0);
}
__device__ __forceinline__ void cp8(uint32_t to, const void* from, bool ok) { CP_ASYNC("ca.shared.global", 8, to, from, ok ? 8 : 0); }
__device__ __forceinline__ void cp4(void* to, const void* from, bool ok) {
    CP_ASYNC("ca.shared.global", 4, (uint32_t)__cvta_generic_to_shared(to), from, ok ? 4 : 0);
}
__device__ __forceinline__ void cp_commit() { CP_GROUP("commit_group;" ::); }
template <int N>  // groups that may still be on their way
__device__ __forceinline__ void cp_wait() { CP_GROUP("wait_group %0;" ::"n"(N)); }
__device__ __forceinline__ void cp_wait_all() { CP_GROUP("wait_all;" ::); }

__device__ __forceinline__ uint32_t warp_or(uint32_t v) {  // of all 32 lanes
#if __CUDA_ARCH__ < 800
    for (int i = 16; i; i /= 2) v |= __shfl_xor_sync(0xffffffffu, v, i);
    return v;
#else
    return __reduce_or_sync(0xffffffffu, v);
#endif
}
