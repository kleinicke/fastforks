#include <cuda_fp16.h>
#include <stdint.h>

// Only the outer two rows/columns of the zero-correlation bias depend on
// position. The rest of the map uses the center of the same 5x5 tile.
extern "C" __global__ void pack(const half* motion, const half* tile, const half* flow, half* out,
        int height, int width, int64_t sb, int64_t sc, int64_t sy, int64_t sx, int64_t count) {
    for (int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x; i<count; i+=int64_t(gridDim.x)*blockDim.x) {
        int c=i%128;
        int64_t p=i/128;
        int x=p%width, y=(p/width)%height;
        if (c < 126) {
            int tx=x<2 ? x : x>=width-2 ? 5-width+x : 2;
            int ty=y<2 ? y : y>=height-2 ? 5-height+y : 2;
            half sum=__hadd(motion[p*126+c],tile[(ty*5+tx)*126+c]);
            out[i]=__hlt(sum,__float2half(0.f)) ? __float2half(0.f) : sum;
        } else {
            out[i]=flow[(p/width/height)*sb+(c-126)*sc+y*sy+x*sx];
        }
    }
}

// ConvNeXt `layer_norm(dwconv7x7(x) + bias)` over channels: x channels-last fp16 [B, H, W, C], 7x7 depthwise
// weights fp32 [49, C], bias / gamma / beta fp16 [C]; out fp16 [B, H, W, C] (rows contiguous). One block per TP
// pixels of one image row, C / 2 threads (two channels each, fp32 accumulation); the conv output is rounded to half
// and the bias added in half as PyTorch's conv + bias does, then a warp per pixel normalizes in fp32.
template <int TP>
__device__ __forceinline__ void dwln7(const half* __restrict__ x, const float* __restrict__ w,
        const half* __restrict__ bias, const half* __restrict__ gamma, const half* __restrict__ beta,
        half* __restrict__ out, int H, int W, int C, float eps) {
    extern __shared__ __align__(16) half sm[];  // [TP][C]
    const int tiles = (W + TP - 1) / TP;
    const int x0 = (blockIdx.x % tiles) * TP;
    const int64_t row = blockIdx.x / tiles;  // b * H + y
    const int y = row % H;
    const int c = threadIdx.x * 2;
    float2 acc[TP];
#pragma unroll
    for (int p = 0; p < TP; ++p) acc[p] = make_float2(0.f, 0.f);
#pragma unroll
    for (int r = 0; r < 7; ++r) {
        const int yy = y + r - 3;
        if (yy < 0 || yy >= H) continue;
        const half2* src = reinterpret_cast<const half2*>(x + ((row + r - 3) * W) * C + c);
        float2 v[TP + 6];
#pragma unroll
        for (int j = 0; j < TP + 6; ++j) {
            const int xx = x0 + j - 3;
            v[j] = (xx >= 0 && xx < W) ? __half22float2(src[int64_t(xx) * (C / 2)]) : make_float2(0.f, 0.f);
        }
#pragma unroll
        for (int s = 0; s < 7; ++s) {
            const float2 k = *reinterpret_cast<const float2*>(w + (r * 7 + s) * C + c);
#pragma unroll
            for (int p = 0; p < TP; ++p) {
                acc[p].x = fmaf(k.x, v[p + s].x, acc[p].x);
                acc[p].y = fmaf(k.y, v[p + s].y, acc[p].y);
            }
        }
    }
    const half2 b2 = *reinterpret_cast<const half2*>(bias + c);
#pragma unroll
    for (int p = 0; p < TP; ++p)
        *reinterpret_cast<half2*>(sm + p * C + c) = __hadd2(__floats2half2_rn(acc[p].x, acc[p].y), b2);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, warps = blockDim.x >> 5;
    if (warp >= warps) return;  // C % 64 == 32: the last half warp only convolves
    const int np = min(TP, W - x0);
    if ((C & 63) == 0) {  // channel pairs: C / 64 <= 12 per lane
        const int per = C >> 6;
        for (int p = warp; p < np; p += warps) {
            float2 v[12];
            float sum = 0.f;
#pragma unroll
            for (int k = 0; k < 12; ++k)
                if (k < per) {
                    v[k] = __half22float2(*reinterpret_cast<const half2*>(sm + p * C + (k * 32 + lane) * 2));
                    sum += v[k].x + v[k].y;
                }
#pragma unroll
            for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float mean = sum / C;
            float sq = 0.f;
#pragma unroll
            for (int k = 0; k < 12; ++k)
                if (k < per) {
                    const float dx = v[k].x - mean, dy = v[k].y - mean;
                    sq = fmaf(dx, dx, fmaf(dy, dy, sq));
                }
#pragma unroll
            for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
            const float rstd = rsqrtf(sq / C + eps);
            half2* dst = reinterpret_cast<half2*>(out + ((row * W) + x0 + p) * C);
#pragma unroll
            for (int k = 0; k < 12; ++k)
                if (k < per) {
                    const int i = k * 32 + lane;
                    const float2 g = __half22float2(reinterpret_cast<const half2*>(gamma)[i]);
                    const float2 t = __half22float2(reinterpret_cast<const half2*>(beta)[i]);
                    dst[i] = __floats2half2_rn((v[k].x - mean) * rstd * g.x + t.x, (v[k].y - mean) * rstd * g.y + t.y);
                }
        }
        return;
    }
    const int per = C >> 5;  // C % 32 == 0, C <= 768
    for (int p = warp; p < np; p += warps) {
        float v[24];
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < 24; ++k)
            if (k < per) { v[k] = __half2float(sm[p * C + k * 32 + lane]); sum += v[k]; }
#pragma unroll
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float mean = sum / C;
        float sq = 0.f;
#pragma unroll
        for (int k = 0; k < 24; ++k)
            if (k < per) { const float d = v[k] - mean; sq = fmaf(d, d, sq); }
#pragma unroll
        for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        const float rstd = rsqrtf(sq / C + eps);
        half* dst = out + ((row * W) + x0 + p) * C;
#pragma unroll
        for (int k = 0; k < 24; ++k)
            if (k < per) {
                const int ch = k * 32 + lane;
                dst[ch] = __float2half_rn((v[k] - mean) * rstd * __half2float(gamma[ch]) + __half2float(beta[ch]));
            }
    }
}

extern "C" __global__ void __launch_bounds__(384) dwln7_8(const half* x, const float* w, const half* bias,
        const half* gamma, const half* beta, half* out, int H, int W, int C, float eps) {
    dwln7<8>(x, w, bias, gamma, beta, out, H, W, C, eps);
}
extern "C" __global__ void __launch_bounds__(384) dwln7_16(const half* x, const float* w, const half* bias,
        const half* gamma, const half* beta, half* out, int H, int W, int C, float eps) {
    dwln7<16>(x, w, bias, gamma, beta, out, H, W, C, eps);
}
extern "C" __global__ void __launch_bounds__(384) dwln7_32(const half* x, const float* w, const half* bias,
        const half* gamma, const half* beta, half* out, int H, int W, int C, float eps) {
    dwln7<32>(x, w, bias, gamma, beta, out, H, W, C, eps);
}
