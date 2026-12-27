// IGEV++ / GREAT-IGEV on AMD GPUs: the original file, but outlook attention loads at most `GROUP` pixels at a time. Unrolled, the
// compiler moves the loads of all 49 window pixels to the front, runs out of registers and keeps them in scratch memory.
#define outlook_k7_c8 nvidia_outlook_k7_c8
#define outlook_k5_c16 nvidia_outlook_k5_c16
#define outlook_k3_c32 nvidia_outlook_k3_c32
#define outlook_k3_c48 nvidia_outlook_k3_c48
#include "igevpp_kernels.cu"
#undef outlook_k7_c8
#undef outlook_k5_c16
#undef outlook_k3_c32
#undef outlook_k3_c48

namespace amd {

// These emit no instruction. No load or store through a pointer without `__restrict__` moves across a fence, and `x` is
// computed before the next one: otherwise the compiler puts the sums off and keeps every loaded pixel.
__device__ __forceinline__ void fence() { asm volatile("" ::: "memory"); }
__device__ __forceinline__ void finish(float& x) { asm volatile("" : "+v"(x)::"memory"); }

// `outlook_body` with fences: same terms, same order of the sums.
template <int K, int C>
__device__ void outlook(const __half* xn, int xs, const __half* v, int vs, const float* wa, const float* ba, __half* O, int B,
                        int H, int W, float scale, float eps) {
    constexpr int KK = K * K, pad = K / 2, GROUP = C <= 16 ? 64 / C : 2;
    const long long N = (long long)H * W;
    GRID_STRIDE(i, (long long)B * N * KK) {
        const long long bm = i / KK, b = bm / N, m = bm - b * N;
        const int r = (int)(i - bm * KK);
        const long long f = m * KK * KK + (long long)r * KK;
        const long long c0 = f / N, q0 = f - c0 * N;  // one 64-bit division instead of one per pixel
        float lg[KK], mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < KK; ++j) {
            if (j % GROUP == 0) fence();
            long long c = c0, q = q0 + j;
            while (q >= N) q -= N, ++c;  // at most once unless the image is smaller than the window
            float x[C];
            loadc<C>(xn + (b * N + q) * xs, x);
            float s = ba[c];
#pragma unroll
            for (int k = 0; k < C; ++k) s += wa[c * C + k] * x[k];
            finish(s);
            lg[j] = s * scale;
            mx = fmaxf(mx, lg[j]);
        }
        float sum = 0.f;
#pragma unroll
        for (int j = 0; j < KK; ++j) {
            lg[j] = __expf(lg[j] - mx);
            sum += lg[j];
        }
        const float pe = 1.f / (1.f + KK * eps), inv = 1.f / sum;
        const int y = (int)(m / W), x0 = (int)(m - (long long)y * W);
        float o[C];
#pragma unroll
        for (int k = 0; k < C; ++k) o[k] = 0.f;
#pragma unroll
        for (int j = 0; j < KK; ++j) {
            const int yy = y + j / K - pad, xx = x0 + j % K - pad;
            if (yy < 0 || yy >= H || xx < 0 || xx >= W) continue;
            const float p = __half2float(__float2half((lg[j] * inv + eps) * pe));  // fp16 weights, as upstream's matmul
            float vv[C];
            loadc<C>(v + (b * N + (long long)yy * W + xx) * vs, vv);
#pragma unroll
            for (int k = 0; k < C; ++k) o[k] += p * vv[k], finish(o[k]);
        }
        storec<C>(O + i * C, o);
    }
}

}  // namespace amd

#define OUTLOOK(KC)                                                                                                         \
    extern "C" __global__ void outlook_##KC(const __half* xn, int xs, const __half* v, int vs, const float* wa,             \
                                            const float* ba, __half* O, int B, int H, int W, float scale, float eps) {      \
        amd::outlook<OUTLOOK_##KC>(xn, xs, v, vs, wa, ba, O, B, H, W, scale, eps);                                          \
    }
OUTLOOK(k7_c8)
OUTLOOK(k5_c16)
OUTLOOK(k3_c32)
OUTLOOK(k3_c48)
