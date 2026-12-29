// `fvm_mb.cu` for AMD GPUs: the stem conv with one copy of its epilogue. The other has one per channel, each with every activation: 42 KB
// of code for 32 channels, which comes from memory again after every launch, at about 1 KB/us (`../hip/fused_conv.h`).
#define fvm_stem_direct nvidia_stem_direct
#include "fvm_mb.cu"
#undef fvm_stem_direct
#include "act.h"

namespace amd {

template <class T> struct Plain { typedef T type; };
template <> struct Plain<__half> { typedef _Float16 type; };

// One output pixel per thread, all K channels; the weights in shared memory. The sums are fp16, as in the other file.
template <int K, class T>
__global__ void __launch_bounds__(128) stem_direct_kernel(const T* x, const __half* w, const __half* b, __half* y, int N, int C, int H, int W,
                                                          int P, int Q, int R, int S, int sh, int sw, int ph, int pw, int act) {
    typedef _Float16 Eight __attribute__((ext_vector_type(8), aligned(16)));
    extern __shared__ __align__(16) __half smem[];
    auto* ws = (__attribute__((address_space(3))) Eight*)(__attribute__((address_space(3))) char*)smem;
    for (int i = threadIdx.x; i < R * S * C * K / 8; i += blockDim.x) ws[i] = *(const __attribute__((address_space(1))) Eight*)(uintptr_t)(w + i * 8);
    __syncthreads();
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel >= N * P * Q) return;
    const int row = pixel / Q, q = pixel - row * Q, n = row / P, p = row - n * P, plane = H * W;
    const auto* from = (const __attribute__((address_space(1))) typename Plain<T>::type*)(uintptr_t)(x + (long long)n * C * plane);
    Eight acc[K / 8] = {};
    for (int r = 0; r < R; ++r) {
        const int h = p * sh - ph + r;
        if (unsigned(h) >= unsigned(H)) continue;
        for (int s = 0; s < S; ++s) {
            const int v = q * sw - pw + s;
            if (unsigned(v) >= unsigned(W)) continue;
            for (int c = 0; c < C; ++c) {
                const _Float16 value = (_Float16)from[(long long)c * plane + h * W + v];
                const auto* taps = ws + ((r * S + s) * C + c) * (K / 8);
#pragma unroll
                for (int k = 0; k < K / 8; ++k) acc[k] = __builtin_elementwise_fma(Eight(value), Eight(taps[k]), acc[k]);
            }
        }
    }
#pragma clang loop unroll(disable)
    for (int k = 0; k < K / 8; ++k) {
        float v[8];
        const Eight bias = b ? *(const __attribute__((address_space(1))) Eight*)(uintptr_t)(b + k * 8) : Eight(0);
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] = (float)acc[0][e] + (float)bias[e];
        activate(v, act);
        Eight o;
#pragma unroll
        for (int e = 0; e < 8; ++e) o[e] = (_Float16)v[e];
        *(__attribute__((address_space(1))) Eight*)(uintptr_t)(y + (long long)pixel * K + k * 8) = o;
#pragma unroll
        for (int j = 1; j < K / 8; ++j) acc[j - 1] = acc[j];
    }
}

}  // namespace amd

// As in the other file. Returns 1 if K is not one of 16, 24, 32, 40, 48, 64, or for more than 2^31 pixels.
extern "C" int fvm_stem_direct(const void* x, int f32, const void* w_t, const void* bias, void* y, int N, int C, int H, int W,
                               int K, int R, int S, int sh, int sw, int ph, int pw, int act, cudaStream_t st) {
    int P = (H + 2 * ph - R) / sh + 1, Q = (W + 2 * pw - S) / sw + 1;
    long long total = (long long)N * P * Q;
    if (total + 127 >= 1ll << 31 || (long long)H * W >= 1ll << 31 || (uintptr_t(w_t) | uintptr_t(bias) | uintptr_t(y)) % 16) return 1;
    int smem = R * S * C * K * 2;
    dim3 grid((total + 127) / 128);
    const __half* wp = (const __half*)w_t; const __half* bp = (const __half*)bias;
    __half* yp = (__half*)y;
#define STEM_K(KK)                                                                                                         \
    if (K == KK) {                                                                                                         \
        if (f32)                                                                                                           \
            amd::stem_direct_kernel<KK, float><<<grid, 128, smem, st>>>((const float*)x, wp, bp, yp, N, C, H, W, P, Q, R, S, sh, \
                                                                   sw, ph, pw, act);                                       \
        else                                                                                                               \
            amd::stem_direct_kernel<KK, __half><<<grid, 128, smem, st>>>((const __half*)x, wp, bp, yp, N, C, H, W, P, Q, R, S,  \
                                                                    sh, sw, ph, pw, act);                                  \
        return (int)cudaGetLastError();                                                                                    \
    }
    STEM_K(16) STEM_K(24) STEM_K(32) STEM_K(40) STEM_K(48) STEM_K(64)
#undef STEM_K
    return 1;
}
