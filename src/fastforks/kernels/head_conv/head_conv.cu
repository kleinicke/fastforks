// Fused ReLU + 3x3 convolution from a float16 NHWC map to one float32 channel (+ bias, optional residual epilogue).
// One output pixel per thread, 16-byte loads (8 channels), weights in shared memory, float32 FMA.
// x: [N, H, W, C] fp16 (C = 8 / 16 / 32 / 64), w: PyTorch's [1, C, 3, 3] fp32 read through its strides (sc, sy, sx:
// any layout, e.g. a channels-last module), b: [1] fp32 or null,
// y / last: [N, H, W] fp32.
// mode 0: y = conv; 1: y = last + conv; 2: y = last + (sigmoid(conv) - 0.5) * 2 (MatAnyone's logit heads).
#include <cuda_fp16.h>
#include <cstdint>

template <int C>
__device__ __forceinline__ void head3x3(const __half* __restrict__ x, const float* __restrict__ w,
                                        const float* __restrict__ b, const float* __restrict__ last,
                                        float* __restrict__ y, int N, int H, int W, int relu, int mode, int sc,
                                        int sy, int sx) {
    __shared__ float sw[9 * C];
    for (int i = threadIdx.x; i < 9 * C; i += blockDim.x) {  // -> [3, 3, C]
        const int c = i % C, k = i / C;
        sw[i] = w[c * sc + (k / 3) * sy + (k % 3) * sx];
    }
    __syncthreads();
    const long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= (long long)N * H * W) return;
    const int px = (int)(p % W);
    const long long t = p / W;
    const int py = (int)(t % H);
    const long long n = t / H;
    float acc = 0.f;
#pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
        const int sy = py + ky - 1;
        if (sy < 0 || sy >= H) continue;
#pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
            const int sx = px + kx - 1;
            if (sx < 0 || sx >= W) continue;
            const uint4* src = reinterpret_cast<const uint4*>(x + ((n * H + sy) * W + sx) * C);
            const float* wk = sw + (ky * 3 + kx) * C;
#pragma unroll
            for (int v = 0; v < C / 8; ++v) {
                uint4 q = __ldg(src + v);
                const __half2* h2 = reinterpret_cast<const __half2*>(&q);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __half22float2(h2[j]);
                    if (relu) {  // torch.relu: NaN stays NaN
                        f.x = f.x < 0.f ? 0.f : f.x;
                        f.y = f.y < 0.f ? 0.f : f.y;
                    }
                    acc = fmaf(f.x, wk[v * 8 + 2 * j], acc);
                    acc = fmaf(f.y, wk[v * 8 + 2 * j + 1], acc);
                }
            }
        }
    }
    if (b) acc += b[0];
    if (mode == 1) {
        acc = last[p] + acc;
    } else if (mode == 2) {
        const float s = 1.f / (1.f + expf(-acc));
        acc = last[p] + (s - 0.5f) * 2.f;
    }
    y[p] = acc;
}

#define HEAD_ARGS                                                                                             \
    const __half *x, const float *w, const float *b, const float *last, float *y, int N, int H, int W, int relu, \
        int mode, int sc, int sy, int sx
#define HEAD_KERNEL(c)                                                                \
    extern "C" __global__ void __launch_bounds__(256) head3x3_c##c##_h(HEAD_ARGS) { \
        head3x3<c>(x, w, b, last, y, N, H, W, relu, mode, sc, sy, sx);                \
    }
HEAD_KERNEL(8)
HEAD_KERNEL(16)
HEAD_KERNEL(32)
HEAD_KERNEL(64)
