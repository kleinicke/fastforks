// The activations of the fused kernels, by the codes of `_optimize/conv_ops.py`: `../act.h` with a `sigmoid` for AMD GPUs
// (tests/test_kernels.py compares the two).
#pragma once
#include <math.h>

#define DEVICE __device__ __forceinline__

// NaN stays NaN, as in PyTorch: fmaxf(NaN, 0) is 0, which hides an overflow
DEVICE float relu(float v) {
#if __CUDA_ARCH__ >= 800  // one instruction, as fmaxf
    asm("max.NaN.f32 %0, %0, 0f00000000;" : "+f"(v));
    return v;
#else
    return v < 0.f ? 0.f : v;
#endif
}
DEVICE float relu(float v, float top) {
    v = relu(v);
#if __CUDA_ARCH__ >= 800
    asm("min.NaN.f32 %0, %0, %1;" : "+f"(v) : "f"(top));
    return v;
#else
    return v > top ? top : v;
#endif
}

// 1 / (1 + exp(-v)), without the rare cases of expf and of a division: a quarter of their instructions, exact to 2 ulp.
DEVICE float sigmoid(float v) {
    return __builtin_amdgcn_rcpf(1.f + __builtin_amdgcn_exp2f(v * -1.4426950408889634f));
}
DEVICE float tangent(float v) { return 2.f * sigmoid(2.f * v) - 1.f; }  // tanh, exact to 2^-23
// act: 0 none, 1 relu, 2 relu6, 3 silu, 4 hardswish, 5 gelu, 6 gelu in its tanh form, 7 / 8 leaky relu (0.2 / 0.01), 9 sigmoid,
// 10 tanh
template <int N>
DEVICE void activate(float (&v)[N], int act) {
    if (!act) return;
    if (__builtin_expect(act <= 2, 1)) {
        const float top = act == 1 ? INFINITY : 6.f;
#pragma unroll
        for (int k = 0; k < N; ++k) v[k] = relu(v[k], top);
    } else if (act == 5 || act == 6) {  // v * sigmoid(v * polynomial(v^2)): exact for the tanh form, to 3e-6 for the normal distribution's integral
        const bool tanh = act == 6;
        const float c0 = tanh ? 1.5957691216f : 1.59565466f, c1 = tanh ? .0713548163f : .0729387152f;
        const float c2 = tanh ? 0.f : -2.49745982e-4f, c3 = tanh ? 0.f : -6.12255351e-5f, c4 = tanh ? 0.f : 2.24444965e-6f;
#pragma unroll
        for (int k = 0; k < N; ++k) {
            const float t = v[k] * v[k];
            v[k] *= sigmoid(v[k] * fmaf(fmaf(fmaf(fmaf(c4, t, c3), t, c2), t, c1), t, c0));
        }
    } else {
#pragma unroll
        for (int k = 0; k < N; ++k) {
            const float x = v[k];
            v[k] = act == 3   ? x * sigmoid(x)
                   : act == 4 ? x * __saturatef(x * (1.f / 6.f) + .5f)
                   : act < 9  ? fmaxf(x, (act == 7 ? .2f : .01f) * x)
                   : act == 9 ? sigmoid(x)
                              : tangent(x);
        }
    }
}
