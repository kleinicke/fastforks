// ZoeDepth's inverse attractor update (AttractorLayerUnnormed, memory efficient, gamma 2, mean) in one pass.
//
// out[n, k, p] = b[n, k, p] + scale * sum_i d_i / (1 + 300 * d_i * d_i), d_i = a[n, i, p] - b[n, k, p], the sum in
// attractor order from zero, every step rounded as PyTorch's sub / addcmul / addcdiv / add (no contraction).
// One thread per pixel: its attractors in registers, a loop over the bins (NCHW float32, coalesced across pixels).

#include <math.h>

#define MAX_ATTRACTORS 16

extern "C" __global__ void attract(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out,
                                   int attractors, int bins, long long hw, float scale, long long count) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    long long n = t / hw, p = t - n * hw;
    float av[MAX_ATTRACTORS];
    const float* an = a + n * attractors * hw + p;
#pragma unroll
    for (int i = 0; i < MAX_ATTRACTORS; ++i) av[i] = i < attractors ? an[i * hw] : 0.f;
    const float* bn = b + n * bins * hw + p;
    float* on = out + n * bins * hw + p;
    for (int k = 0; k < bins; ++k) {
        float bk = bn[k * hw], delta = 0.f;
#pragma unroll
        for (int i = 0; i < MAX_ATTRACTORS; ++i) {
            if (i < attractors) {
                float d = __fsub_rn(av[i], bk);
                float tt = __fadd_rn(1.f, __fmul_rn(__fmul_rn(300.f, d), d));
                delta = __fadd_rn(delta, __fdiv_rn(d, tt));
            }
        }
        on[k * hw] = __fadd_rn(bk, __fmul_rn(scale, delta));
    }
}

// The depth of ConditionalLogBinomial: sum_k softmax_k((logc[k] + k log p + (bins - 1 - k) log(1 - p)) / t) * centers[k], with
// p = p0 / (p0 + p1) and t = lo + (hi - lo) * t0 / (t0 + t1) of the MLP's four maps pt [N, 4, h, w] (each + eps), centers
// [N, bins, h, w]. One thread per pixel. The terms' largest exponent is that of the mode, which a first loop finds.
extern "C" __global__ void binomial_depth(const float* __restrict__ pt, const float* __restrict__ centers, const float* __restrict__ logc,
                                          float* __restrict__ out, int bins, float eps, float lo, float hi, long long hw, long long count) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const long long n = i / hw, at = i - n * hw;
    pt += n * 4 * hw + at, centers += n * bins * hw + at;
    const float p0 = pt[0] + eps, p1 = pt[hw] + eps, t0 = pt[2 * hw] + eps, t1 = pt[3 * hw] + eps;
    const float p = p0 / (p0 + p1), t = (hi - lo) * (t0 / (t0 + t1)) + lo;
    const float a = logf(fminf(fmaxf(p, eps), 1.f)), b = logf(fminf(fmaxf(1.f - p, eps), 1.f)), over = 1.f / t;
    auto exponent = [&](int k) { return (logc[k] + k * a + (bins - 1 - k) * b) * over; };
    float top = -INFINITY, sum = 0.f, depth = 0.f;
    for (int k = 0; k < bins; ++k) top = fmaxf(top, exponent(k));
    for (int k = 0; k < bins; ++k) {
        const float e = expf(exponent(k) - top);
        sum += e, depth = fmaf(e, centers[k * hw], depth);
    }
    out[i] = depth / sum;
}
