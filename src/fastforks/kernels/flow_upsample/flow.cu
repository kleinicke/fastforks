#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

// Merge the nine-neighbour mask softmax, zero-padded unfolding, weighted sum and pixel shuffle.
extern "C" __global__ void convex(const float* flow, const float* mask, float* out,
    int height, int width, int scale, int64_t count) {
    const int out_w = scale * width, out_h = scale * height;
    const int64_t plane = (int64_t)height * width;
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < count; i += (int64_t)blockDim.x * gridDim.x) {
        int x = i % out_w, y = (i / out_w) % out_h;
        int64_t b = i / out_w / out_h;
        int low_x = x / scale, low_y = y / scale;
        int inner = (y % scale) * scale + x % scale;
        int64_t step = scale * scale * plane;
        const float* logits = mask + b * 9 * step + inner * plane + low_y * width + low_x;
        float w[9], largest = -INFINITY;
        #pragma unroll
        for (int j=0; j<9; ++j) { w[j]=logits[j*step]; largest=fmaxf(largest,w[j]); }
        float sum = 0.f;
        #pragma unroll
        for (int j=0; j<9; ++j) { w[j]=expf(w[j]-largest); sum+=w[j]; }
        float vx=0.f, vy=0.f;
        #pragma unroll
        for (int j=0; j<9; ++j) {
            const int xx=low_x + j%3-1, yy=low_y+j/3-1;
            if (xx>=0 && xx<width && yy>=0 && yy<height) {
                const int64_t k=b*2*plane+yy*width+xx;
                const float p=w[j]/sum;
                vx += p * (scale * flow[k]);
                vy += p * (scale * flow[k + plane]);
            }
        }
        const int64_t out_plane = (int64_t)out_h * out_w;
        out[i+b*out_plane]=vx;
        out[i+(b+1)*out_plane]=vy;
    }
}

// FlowFormer's broad attention (`BroadMultiHeadAttention`, the Small model: 8 heads of 4 channels, 4 latent tokens):
// for each map n, out[n, i, h 4 + d] = sum_j softmax_j(s[n, j, h, i]) v[n, j, h 4 + d] with s = k[n, j, h 4 + :] . qs[h, :, i]
// (qs: the scaled queries, fp16 values). Torch's path (a GEMM, a dim-1 softmax and an einsum with three permuted
// copies) is mirrored in its roundings: the scores and the probabilities are rounded to fp16, sums in fp32.
// k, v [n, J, 32] fp16 contiguous (J <= BA_MAX_J); qs [32 (h, i)][4] fp32; out [n, 4, 32] fp16. One block of 256 per map.
#define BA_MAX_J 512
extern "C" __global__ void __launch_bounds__(256) broad_attn_h8i4d4(const __half* __restrict__ k, const __half* __restrict__ v,
                                                                    const float* __restrict__ qs, __half* __restrict__ out,
                                                                    int J) {
    __shared__ __half s[BA_MAX_J][32];
    __shared__ float col_max[32], col_sum[32], q[32][4];
    const int n = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const __half* kn = k + (long long)n * J * 32;
    const __half* vn = v + (long long)n * J * 32;
    if (t < 128) q[t >> 2][t & 3] = qs[t];
    __syncthreads();
    for (int j = t; j < J; j += 256) {
        __align__(16) __half kr[32];
#pragma unroll
        for (int u = 0; u < 4; ++u) reinterpret_cast<uint4*>(kr)[u] = __ldg(reinterpret_cast<const uint4*>(kn + j * 32) + u);
#pragma unroll
        for (int c = 0; c < 32; ++c) {  // c = h 4 + i
            int h = c >> 2;
            float acc = 0.f;
#pragma unroll
            for (int d = 0; d < 4; ++d) acc = fmaf(__half2float(kr[h * 4 + d]), q[c][d], acc);
            s[j][c] = __float2half(acc);
        }
    }
    __syncthreads();
    // column statistics: warp w takes columns 4 w .. 4 w + 3
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        int c = warp * 4 + u;
        float m = -INFINITY;
        for (int j = lane; j < J; j += 32) m = fmaxf(m, __half2float(s[j][c]));
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float sum = 0.f;
        for (int j = lane; j < J; j += 32) sum += expf(__half2float(s[j][c]) - m);
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if (lane == 0) { col_max[c] = m; col_sum[c] = sum; }
    }
    __syncthreads();
    // the probabilities in place, fp16 as torch's softmax writes them
    for (int e = t; e < J * 32; e += 256) {
        int c = e & 31;
        s[e >> 5][c] = __float2half(expf(__half2float(s[e >> 5][c]) - col_max[c]) / col_sum[c]);
    }
    __syncthreads();
    // outputs: o = (i, h, d), 128 of them, two threads each (even / odd j)
    const int o = t >> 1, half_id = t & 1;
    const int i = o >> 5, ch = o & 31, h = ch >> 2;
    const int c = h * 4 + i;
    float acc = 0.f;
    for (int j = half_id; j < J; j += 2) acc = fmaf(__half2float(s[j][c]), __half2float(vn[j * 32 + ch]), acc);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (!half_id) out[(long long)n * 128 + i * 32 + ch] = __float2half(acc);
}

// FlowFormer's SepConvGRU with a float32 state, channels last. `gru_gate`: from the gate conv's fp16 output g
// [P, 2 hd] (z then r), z = sigmoid(g[:hd]) to `z` (fp32 [P, hd]) and fp16(r h) into the [h | x] buffer `hx`
// (row stride `ld`). `gru_blend`: h' = lerp(h, tanh(q), z) to `out`, and fp16(h') into `hx` unless it is null.
// The arithmetic is torch's (`sigmoid_`, `tanh_`, `lerp`) in fp32; the convs' fp16 biases (null: none) are added
// first, rounded to fp16 as cuDNN's separate bias pass.
__device__ __forceinline__ float gru_sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

__device__ __forceinline__ float gru_in(const __half* x, const __half* bias, long long i, int c) {
    // the conv's fp16 output plus its bias, rounded to fp16 as the separate add
    return bias ? __half2float(__float2half(__half2float(x[i]) + __half2float(bias[c]))) : __half2float(x[i]);
}

extern "C" __global__ void gru_gate(const __half* __restrict__ g, const __half* __restrict__ bias,
                                    const float* __restrict__ h, __half* __restrict__ hx, float* __restrict__ z,
                                    long long count, int hd, int ld) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (long long)gridDim.x * blockDim.x) {
        long long p = i / hd;
        int c = (int)(i - p * hd);
        z[i] = gru_sigmoid(gru_in(g, bias, p * 2 * hd + c, c));
        float r = gru_sigmoid(gru_in(g, bias, p * 2 * hd + hd + c, hd + c));
        hx[p * ld + c] = __float2half(r * h[i]);
    }
}

extern "C" __global__ void gru_blend(const __half* __restrict__ q, const __half* __restrict__ bias,
                                     const float* __restrict__ z, const float* __restrict__ h, float* __restrict__ out,
                                     __half* __restrict__ hx, long long count, int hd, int ld) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (long long)gridDim.x * blockDim.x) {
        float self = h[i], end = tanhf(gru_in(q, bias, i, (int)(i % hd))), w = z[i];
        float v = fabsf(w) < 0.5f ? self + w * (end - self) : end - (end - self) * (1.f - w);
        out[i] = v;
        if (hx) {
            long long p = i / hd;
            hx[p * ld + (i - p * hd)] = __float2half(v);
        }
    }
}

// Inference BatchNorm and LeakyReLU in place over a channels-last fp16 map (NeuFlow v2's backbone ConvBlocks): one
// pass instead of cuDNN's batch norm and torch's activation. The BatchNorm output is rounded to fp16 as cuDNN writes
// it, then the activation `x > 0 ? x : x * slope` in float, rounded again, as torch's leaky_relu.
// x [N, H, W, C] contiguous (channels-last), C % 8 == 0; scale = w / sqrt(var + eps), shift = b - mean * scale.
extern "C" __global__ void bn_leaky_cl(__half* __restrict__ x, const float* __restrict__ scale,
                                       const float* __restrict__ shift, long long vectors, int C, float slope) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < vectors;
         i += (long long)gridDim.x * blockDim.x) {
        int c0 = (int)((i * 8) % C);
        uint4 raw = reinterpret_cast<uint4*>(x)[i];
        __half* h = reinterpret_cast<__half*>(&raw);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = __half2float(__float2half(fmaf(__half2float(h[j]), scale[c0 + j], shift[c0 + j])));
            h[j] = __float2half(v > 0.f ? v : v * slope);
        }
        reinterpret_cast<uint4*>(x)[i] = raw;
    }
}
