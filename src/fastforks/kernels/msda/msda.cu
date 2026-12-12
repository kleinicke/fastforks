#include <cuda_fp16.h>
#include <stdint.h>

// One lane per value channel. All channels of a head share offsets and attention weights.
extern "C" __global__ void deform_sample(const half* value, const int64_t* shapes, const int64_t* start,
    const half* locations, const half* weights, half* out, int length, int queries, int heads,
    int channels, int levels, int points, int64_t count) {
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < count; i += (int64_t)blockDim.x * gridDim.x) {
        int64_t row = i / channels;
        int head = row % heads, batch = row / heads / queries, channel = i % channels;
        half total = __float2half(0.f);
        for (int l = 0; l < levels; ++l) {
            int h = shapes[2*l], w = shapes[2*l+1];
            float accum = 0.f;
            for (int p = 0; p < points; ++p) {
                int64_t k = (row*levels+l)*points+p;
                half2 uv = reinterpret_cast<const half2*>(locations)[k];
                half2 grid = __hsub2(__hmul2(uv, __float2half2_rn(2.f)), __float2half2_rn(1.f));
                float x = ((__low2float(grid)+1.f)*w-1.f)*0.5f, y = ((__high2float(grid)+1.f)*h-1.f)*0.5f;
                if (!(x>-1.f && x<w && y>-1.f && y<h)) continue;
                int left = __float2int_rd(x), top = __float2int_rd(y);
                float dx=x-left, dy=y-top, sample=0.f;
                #pragma unroll
                for (int iy=0; iy<2; ++iy) {
                    #pragma unroll
                    for (int ix=0; ix<2; ++ix) {
                        int yy=top+iy, xx=left+ix;
                        if (xx>=0 && xx<w && yy>=0 && yy<h) {
                            int64_t token = batch*(int64_t)length + start[l] + yy*w + xx;
                            sample += (ix?dx:1.f-dx)*(iy?dy:1.f-dy)*__half2float(value[(token*heads+head)*channels+channel]);
                        }
                    }
                }
                accum += __half2float(__hmul(__float2half_rn(sample),weights[k]));
            }
            total = __hadd(total,__float2half_rn(accum));
        }
        out[i]=total;
    }
}

// deform_sample with 8 channels per lane (one 16-byte load per corner, 32-bit indices): the same operations per channel,
// bit-identical. 2.2-3.3x faster on the Orin Nano (Grounding DINO's encoder layer 26.4 -> 7.9 ms). Needs channels % 8
// == 0, 16-byte aligned value / out, at most 8 levels and indices below 2^30 (`sample` checks).
extern "C" __global__ void deform_sample8(const half* value, const int64_t* shapes, const int64_t* start,
    const half* locations, const half* weights, half* out, int length, int queries, int heads,
    int channels, int levels, int points, int64_t count) {
    constexpr int V = 8, V2 = V / 2;
    struct alignas(16) Vec { half2 h[V2]; };
    const int groups = channels / V, n = (int)(count / V);
    int hs[8], ws[8]; int64_t st[8];
    for (int l = 0; l < levels; ++l) { hs[l] = shapes[2*l]; ws[l] = shapes[2*l+1]; st[l] = start[l]; }
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        int row = i / groups, grp = i - row * groups;
        int head = row % heads, batch = row / heads / queries;
        const Vec* vv = reinterpret_cast<const Vec*>(value) + head * groups + grp;
        half total[V];
        #pragma unroll
        for (int c = 0; c < V; ++c) total[c] = __float2half(0.f);
        for (int l = 0; l < levels; ++l) {
            int h = hs[l], w = ws[l];
            float accum[V];
            #pragma unroll
            for (int c = 0; c < V; ++c) accum[c] = 0.f;
            for (int p = 0; p < points; ++p) {
                int k = (row*levels+l)*points+p;
                half2 uv = reinterpret_cast<const half2*>(locations)[k];
                half2 grid = __hsub2(__hmul2(uv, __float2half2_rn(2.f)), __float2half2_rn(1.f));
                float x = ((__low2float(grid)+1.f)*w-1.f)*0.5f, y = ((__high2float(grid)+1.f)*h-1.f)*0.5f;
                if (!(x>-1.f && x<w && y>-1.f && y<h)) continue;
                int left = __float2int_rd(x), top = __float2int_rd(y);
                float dx=x-left, dy=y-top, s[V];
                #pragma unroll
                for (int c = 0; c < V; ++c) s[c] = 0.f;
                #pragma unroll
                for (int iy=0; iy<2; ++iy) {
                    #pragma unroll
                    for (int ix=0; ix<2; ++ix) {
                        int yy=top+iy, xx=left+ix;
                        if (xx>=0 && xx<w && yy>=0 && yy<h) {
                            int64_t token = batch*(int64_t)length + st[l] + yy*w + xx;
                            float cw = (ix?dx:1.f-dx)*(iy?dy:1.f-dy);
                            Vec v = vv[token*heads*groups];
                            #pragma unroll
                            for (int c = 0; c < V2; ++c) {
                                float2 f = __half22float2(v.h[c]);
                                s[2*c] += cw*f.x; s[2*c+1] += cw*f.y;
                            }
                        }
                    }
                }
                half wk = weights[k];
                #pragma unroll
                for (int c = 0; c < V; ++c) accum[c] += __half2float(__hmul(__float2half_rn(s[c]),wk));
            }
            #pragma unroll
            for (int c = 0; c < V; ++c) total[c] = __hadd(total[c],__float2half_rn(accum[c]));
        }
        Vec o;
        #pragma unroll
        for (int c = 0; c < V2; ++c) o.h[c] = __halves2half2(total[2*c], total[2*c+1]);
        reinterpret_cast<Vec*>(out)[i] = o;
    }
}
