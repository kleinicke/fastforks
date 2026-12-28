// `fvm_conv.cu` for AMD GPUs, with the layout change that MIOpen's Winograd convolutions need: they are channels-first.
#include "fvm_conv.cu"

struct Planes {  // see `fvm_to_planes`
    const Hf* x;
    Hf* y;
    int D, C, HW, T, O, stride, pad, first;
};

// 8 pixels of 8 channels per thread, 64 x 64 per block.
__global__ __attribute__((amdgpu_flat_work_group_size(64, 64))) void to_planes_kernel(Planes const p) {
    const int total = p.T * p.C, high = (p.HW + 63) / 64, wide = (total + 63) / 64, b = blockIdx.x, map = b / (high * wide);
    const int q = b % (high * wide) / wide * 64 + threadIdx.x / 8 * 8, k = b % wide * 64 + threadIdx.x % 8 * 8;
    const int count = min(8, p.HW - q), tap = k / p.C, c = k % p.C, at = p.first + map;
    if (k >= total || count <= 0) return;
    const int plane = at % p.O * p.stride - p.pad + tap;
    Hf* to = p.y + ((long long)map * total + k) * p.HW + q;
    const bool in = unsigned(plane) < unsigned(p.D);
    const Hf* from = p.x + (((long long)(at / p.O) * p.D + (in ? plane : 0)) * p.HW + q) * p.C + c;
    if (count < 8) {
        for (int i = 0; i < count; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j) to[(long long)j * p.HW + i] = in ? from[(long long)i * p.C + j] : Hf(0.f);
        return;
    }
    Square s;
#pragma unroll
    for (int i = 0; i < 8; ++i) s.load(i, from + (long long)i * p.C);
    s.turn();
    if (!in) s = Square{};
#pragma unroll
    for (int j = 0; j < 8; ++j) s.store(j, to + (long long)j * p.HW);
}

// Maps `first` ... `first` + `count` - 1 of the N * O outputs' inputs, channels-first: y [count, T, C, HW] with y[n * O + o, t] =
// x[n, o * stride - pad + t], zeros outside; x [N, D, HW, C] fp16, C % 8 == 0. A 3-D conv is a 2-D one of its T planes' channels.
extern "C" int fvm_to_planes(const void* x, void* y, int D, int C, int HW, int T, int O, int stride, int pad, int first, int count,
                             cudaStream_t st) {
    if (C % 8 || uintptr_t(x) % 16) return 1;
    if (count * (long long)HW < 1) return 0;
    const Planes p{(const Hf*)x, (Hf*)y, D, C, HW, T, O, stride, pad, first};
    to_planes_kernel<<<count * ((HW + 63) / 64) * ((T * C + 63) / 64), 64, 0, st>>>(p);
    return cudaGetLastError() == cudaSuccess ? 0 : 3;
}
