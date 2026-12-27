// CUDA's names for a HIP compiler: `tools/build_hip_kernels.py` puts this directory first on the include path, so the
// kernels' `#include <cuda_runtime.h>` and `<cuda_fp16.h>` find these files. HIP has most of CUDA's kernel language under
// the same names; here is the rest that the kernels use. `__CUDA_ARCH__` stays undefined: code behind it takes its plain
// C++ branch. Waves have 32 lanes (RDNA), as CUDA's warps.
#pragma once
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <stdint.h>

#ifndef __forceinline__
#define __forceinline__ inline __attribute__((always_inline))
#endif
#define HIP_DEVICE __device__ __forceinline__

using __nv_bfloat16 = __hip_bfloat16;
using __nv_bfloat162 = __hip_bfloat162;
using cudaStream_t = hipStream_t;
#define cudaError_t hipError_t
#define cudaSuccess hipSuccess
#define cudaErrorInvalidValue hipErrorInvalidValue
#define cudaGetDevice hipGetDevice
#define cudaGetLastError hipGetLastError
#define cudaGetErrorString hipGetErrorString
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeMaxSharedMemoryPerBlock
// HIP launches with any dynamic shared memory without asking
#define cudaFuncSetAttribute(...) hipSuccess
#define CUDART_INF_F __builtin_huge_valf()
#define CUDART_INF __builtin_huge_val()

// CUDA's `_sync` forms take a 32-bit mask of the lanes; every kernel here passes all of them.
template <class T>
HIP_DEVICE T hip_shfl(uint32_t, T v, int lane, int width = 32) { return __shfl(v, lane, width); }
template <class T>
HIP_DEVICE T hip_shfl_xor(uint32_t, T v, int lane, int width = 32) { return __shfl_xor(v, lane, width); }
template <class T>
HIP_DEVICE T hip_shfl_up(uint32_t, T v, int lanes, int width = 32) { return __shfl_up(v, lanes, width); }
template <class T>
HIP_DEVICE T hip_shfl_down(uint32_t, T v, int lanes, int width = 32) { return __shfl_down(v, lanes, width); }
template <class T>
HIP_DEVICE T __ldcg(const T* p) { return *(const volatile T*)p; }  // what other threads have stored since
HIP_DEVICE uint32_t hip_ballot(uint32_t, int p) { return (uint32_t)__ballot(p); }
HIP_DEVICE int hip_any(uint32_t, int p) { return __ballot(p) != 0; }
HIP_DEVICE int hip_all(uint32_t, int p) { return __ballot(!p) == 0; }
HIP_DEVICE uint32_t hip_reduce_or(uint32_t, uint32_t v) {
    for (int i = 16; i; i /= 2) v |= __shfl_xor(v, i, 32);
    return v;
}
#define __shfl_sync hip_shfl
#define __shfl_xor_sync hip_shfl_xor
#define __shfl_up_sync hip_shfl_up
#define __shfl_down_sync hip_shfl_down
#define __ballot_sync hip_ballot
#define __any_sync hip_any
#define __all_sync hip_all
#define __reduce_or_sync hip_reduce_or

#define HIP_HALF2(name, one) \
    HIP_DEVICE __half2 name(__half2 a, __half2 b) { return {one(__low2half(a), __low2half(b)), one(__high2half(a), __high2half(b))}; }
HIP_HALF2(__hmax2, __hmax)
HIP_HALF2(__hmin2, __hmin)
HIP_HALF2(__hmax2_nan, __hmax_nan)
HIP_HALF2(__hmin2_nan, __hmin_nan)
#undef HIP_HALF2
HIP_DEVICE __nv_bfloat16 __float2bfloat16_rn(float v) { return __float2bfloat16(v); }
HIP_DEVICE __nv_bfloat162 __floats2bfloat162_rn(float a, float b) { return {__float2bfloat16(a), __float2bfloat16(b)}; }
