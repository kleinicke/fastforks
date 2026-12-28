// `fvm_r3.cu` for AMD GPUs: the grouped conv on the matrix instructions of RDNA 3 (`../hip/fused_conv.h`), the others as they are.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

struct EpiArgs {
    __half* y;
    long long ldy;
    int act;
};
#include "fused_conv.h"
DEVICE void store(EpiArgs const& e, long long p, int n, int, float (&v)[8]) {
    activate(v, e.act);
    put8(e.y + p * e.ldy + n, pack(v));
}

#define fvm_gconv2 nvidia_gconv2
#include "fvm_r3.cu"
#undef fvm_gconv2

namespace amd {

// One group per blockIdx.y: a conv of `p.C` of the `p.ldx` channels of x, `p.K` filters.
template <class F>
__global__ __attribute__((amdgpu_flat_work_group_size(F::Threads, F::Threads))) void group_kernel(Params P) {
    const int g = blockIdx.y, rows = P.p.N * P.p.P * P.p.Q, across = (P.p.K + F::TN - 1) / F::TN;
    P.p.x += g * P.p.C;
    P.p.w += (long long)g * P.p.K * P.p.R * P.p.S * P.p.C;
    if (P.p.bias) P.p.bias += g * P.p.K;
    P.e.y += g * P.p.K;
    F::run(P, blockIdx.x / across * F::TM, blockIdx.x % across * F::TN, rows);
}

template <class F>
int run(Conv const& p, EpiArgs const& e, int groups, cudaStream_t st) {
    const int rows = p.N * p.P * p.Q;
    const Params P{p, e, p.P * p.Q, p.P * p.Q, p.Q};
    group_kernel<F><<<dim3((rows + F::TM - 1) / F::TM * ((p.K + F::TN - 1) / F::TN), groups), F::Threads, F::Bytes, st>>>(P);
    return (int)cudaGetLastError();
}

}  // namespace amd

// As in the other file; `cfg` is not used: of 8 tiles the smallest is the fastest or within 4 % on all 8 shapes measured (RegNet, ResNeXt).
extern "C" int fvm_gconv2(const void* x, const void* w, const void* bias, void* y, int N, int H, int W, int C, int K, int GW, int R,
                          int S, int sh, int sw, int ph, int pw, int act, int ldy, int, cudaStream_t st) {
    const int groups = C / GW;
    Conv p = conv2d(x, w, N, H, W, GW, K / groups, R, S, ph, pw, sh, sw, bias);
    p.ldx = C;
    const EpiArgs e{(__half*)y, ldy, act};
    if ((uintptr_t(x) | uintptr_t(w) | uintptr_t(bias)) % 16) return 1;
    return amd::run<Alone<1, 2, false>>(p, e, groups, st);
}
