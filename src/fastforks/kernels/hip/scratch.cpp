// In every shared library for AMD GPUs (tools/build_hip_kernels.py): one launch that gives PyTorch's queue the private memory that
// the library's kernels need. See `_reserve_scratch` in _core/kernels.py.
#include <hip/hip_runtime.h>

static __global__ void reserve_kernel(int* out, int n) {
    volatile int v[SCRATCH_BYTES / 4];
#pragma unroll 1
    for (int i = 0; i < SCRATCH_BYTES / 4; i += 16) v[(i + n) % (SCRATCH_BYTES / 4)] = i;
    if (n < 0) out[threadIdx.x] = v[threadIdx.x % (SCRATCH_BYTES / 4)];
}

// Bytes per thread, or the negative error. The current device must be idle.
extern "C" int reserve_scratch() {
    reserve_kernel<<<4096, 256, 0, nullptr>>>(nullptr, 1);
    if (const int e = hipGetLastError()) return -e;
    if (const int e = hipDeviceSynchronize()) return -e;
    return SCRATCH_BYTES;
}
