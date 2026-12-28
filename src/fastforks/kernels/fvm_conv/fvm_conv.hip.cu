// `fvm_conv.cu` for AMD GPUs, with the layout change that MIOpen's Winograd convolutions need: they are channels-first.
#include "fvm_conv.cu"

// y [N, C, HW] = x [N, HW, C], fp16, C % 8 == 0: 8 pixels of 8 channels per thread, 64 x 64 per block.
__global__ __attribute__((amdgpu_flat_work_group_size(64, 64))) void to_planes_kernel(const Hf* x, Hf* y, int C, int HW) {
    const int high = (HW + 63) / 64, wide = (C + 63) / 64, b = blockIdx.x, image = b / (high * wide);
    const int q = b % (high * wide) / wide * 64 + threadIdx.x / 8 * 8, c = b % wide * 64 + threadIdx.x % 8 * 8, count = min(8, HW - q);
    if (c >= C || count <= 0) return;
    const Hf* from = x + ((long long)image * HW + q) * C + c;
    Hf* to = y + ((long long)image * C + c) * HW + q;
    if (count < 8) {
        for (int i = 0; i < count; ++i)
#pragma unroll
            for (int k = 0; k < 8; ++k) to[(long long)k * HW + i] = from[(long long)i * C + k];
        return;
    }
    Square s;
#pragma unroll
    for (int i = 0; i < 8; ++i) s.load(i, from + (long long)i * C);
    s.turn();
#pragma unroll
    for (int k = 0; k < 8; ++k) s.store(k, to + (long long)k * HW);
}

extern "C" int fvm_to_planes(const void* x, void* y, int N, int C, int HW, cudaStream_t st) {
    if (C % 8 || uintptr_t(x) % 16) return 1;
    if (N * (long long)HW < 1) return 0;
    to_planes_kernel<<<N * ((HW + 63) / 64) * ((C + 63) / 64), 64, 0, st>>>((const Hf*)x, (Hf*)y, C, HW);
    return cudaGetLastError() == cudaSuccess ? 0 : 3;
}
