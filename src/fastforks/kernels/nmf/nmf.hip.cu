// AMD build of `nmf.cu`: the rank-16 step (`step`) holds x in registers. Its two slots of x are 64 KB at 1024 channels, all the
// shared memory an AMD block can have.
#include "nmf.cu"
#include "wmma.h"

// As `step` and with its arguments: a wave has W columns of x
template <int W>
DEVICE void step_amd(Global x, Global b16, const float* gram, const float* scale, const float* gain, float* c, float* out, Hf* c16, int N, int D,
                     int rows) {
    __shared__ float part[WARPS * S * S], g[S * S], old[S * S], now[S * S];
    const int tid = threadIdx.x, lane = tid & 15, wave = tid >> 5, high = upper(), row = tid / S, column = tid % S;
    const int first = blockIdx.x * rows, end = min(first + rows, N);
    float v = 0.f;
    for (int p = 0; p < D / 64; ++p) v += gram[p * S * S + tid];
    g[tid] = v;
    Half16 bases[W / 16];
#pragma unroll
    for (int k = 0; k < W / 16; ++k) bases[k] = transpose(load(b16 + (wave * W + k * 16 + lane) * S, false));
    Float8 sum[W / 16] = {};
    float own = 0.f;
#pragma unroll 1
    for (int start = first; start < end; start += S) {
        Half16 a[W / 16] = {};
        if (start + lane < N) {
#pragma unroll
            for (int k = 0; k < W / 16; ++k) a[k] = load(x + (int64_t)(start + lane) * D + wave * W + k * 16, false);
        }
        Float8 num = {};
#pragma unroll
        for (int k = 0; k < W / 16; ++k) num = multiply(a[k], bases[k], num);
#pragma unroll
        for (int e = 0; e < 8; ++e) part[(wave * S + 2 * e + high) * S + lane] = num[e];
        __syncthreads();
        const int r = start + row;
        v = 0.f;
#pragma unroll
        for (int p = 0; p < WARPS; ++p) v += part[p * S * S + tid];
        if (gain) {
            old[tid] = r < N ? c[(int64_t)r * S + column] * gain[column] : 0.f;
        } else {
            now[tid] = v;
            __syncthreads();
            float most = now[row * S], all = 0.f;
#pragma unroll
            for (int i = 1; i < S; ++i) most = fmaxf(most, now[row * S + i]);
#pragma unroll
            for (int i = 0; i < S; ++i) all += expf(now[row * S + i] - most);
            old[tid] = expf(v - most) / all;
        }
        __syncthreads();
        float den = EPS / scale[column];
#pragma unroll
        for (int i = 0; i < S; ++i) den += old[row * S + i] * g[i * S + column];
        v = old[tid] * v / den;
        now[tid] = v;
        if (r < N) {
            if (out) c[(int64_t)r * S + column] = v;
            else c16[(int64_t)r * S + column] = __float2half_rn(v);
        }
        __syncthreads();
        if (out) {
            Half16 b;
#pragma unroll
            for (int i = 0; i < S; ++i) b[i] = (_Float16)now[i * S + lane];
#pragma unroll
            for (int k = 0; k < W / 16; ++k) sum[k] = multiply(transpose(a[k]), b, sum[k]);
#pragma unroll
            for (int i = 0; i < S; ++i) own += now[i * S + row] * now[i * S + column];
        }
        __syncthreads();
    }
    if (!out) return;
    out += (int64_t)blockIdx.x * (D + S) * S;
    out[D * S + tid] = own;
#pragma unroll
    for (int k = 0; k < W / 16; ++k)
#pragma unroll
        for (int e = 0; e < 8; ++e) out[(wave * W + k * 16 + 2 * e + high) * S + lane] = sum[k][e];
}
#define STEP_AMD(D_)                                                                                                                              \
    extern "C" __global__ void __launch_bounds__(WARPS * 32) step_##D_##_amd(const Hf* x, const Hf* b16, const float* gram, const float* scale, \
                                                                             const float* gain, float* c, float* out, Hf* c16, int N, int rows) { \
        step_amd<D_ / WARPS>((Global)x, (Global)b16, gram, scale, gain, c, out, c16, N, D_, rows);                                            \
    }
STEP_AMD(256)
STEP_AMD(512)
STEP_AMD(1024)
