// ZoeDepth's inverse attractor update (AttractorLayerUnnormed, memory efficient, gamma 2, mean) in one pass.
//
// out[n, k, p] = b[n, k, p] + scale * sum_i d_i / (1 + 300 * d_i * d_i), d_i = a[n, i, p] - b[n, k, p], the sum in
// attractor order from zero, every step rounded as PyTorch's sub / addcmul / addcdiv / add (no contraction).
// One thread per pixel: its attractors in registers, a loop over the bins (NCHW float32, coalesced across pixels).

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
