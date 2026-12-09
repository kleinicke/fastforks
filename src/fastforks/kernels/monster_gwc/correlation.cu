#include <cuda_fp16.h>
#include <stdint.h>

__device__ float pixel(const half* f, int x, int y, int w, int h, int64_t sy, int64_t sx) {
    if (x < 0 || y < 0 || x >= w || y >= h) return 0.f;
    return __half2float(f[int64_t(y)*sy + int64_t(x)*sx]);
}

// Pinned upstream maps coordinates with (size-1), then samples them with
// align_corners=false. Keep both transforms and zero padding at all four edges.
extern "C" __global__ void selective(const half* left, const half* right, const float* disp, half* out,
        int groups, int channels, int d, int h, int w,
        int64_t lb, int64_t lc, int64_t ly, int64_t lx, int64_t rb, int64_t rc, int64_t ry, int64_t rx, int64_t count) {
    int lane = threadIdx.x % 32;
    for (int64_t i = (int64_t(blockIdx.x)*blockDim.x+threadIdx.x)/32; i < count; i += int64_t(gridDim.x)*blockDim.x/32) {
        int x=i%w, y=(i/w)%h, z=(i/w/h)%d, g=(i/w/h/d)%groups;
        int64_t b=i/w/h/d/groups;
        float disparity=disp[((b*d+z)*h+y)*w+x];
        float sum=0.f;
        if (isfinite(disparity) && x >= disparity) {
            float nx = __fmul_rn(x-disparity, 2.f/(w-1))-1.f, ny = __fmul_rn(float(y), 2.f/(h-1))-1.f;
            float px = ((nx+1.f)*w-1.f)*.5f, py = ((ny+1.f)*h-1.f)*.5f;
            if (px > -1.f && px < w && py > -1.f && py < h) {
                int x0=int(floorf(px)), y0=int(floorf(py)), x1=x0+1, y1=y0+1;
                float nw=(x1-px)*(y1-py), ne=(px-x0)*(y1-py), sw=(x1-px)*(py-y0), se=(px-x0)*(py-y0);
                int n=channels/groups;
                for (int j=lane;j<n;j+=32) {
                    int c=g*n+j;
                    const half* f=right+b*rb+c*rc;
                    float value=pixel(f,x0,y0,w,h,ry,rx)*nw;
                    value=fmaf(pixel(f,x1,y0,w,h,ry,rx),ne,value);
                    value=fmaf(pixel(f,x0,y1,w,h,ry,rx),sw,value);
                    value=fmaf(pixel(f,x1,y1,w,h,ry,rx),se,value);
                    sum += __fmul_rn(value,__half2float(left[b*lb+c*lc+y*ly+x*lx]));
                }
            }
        }
        for (int delta=16;delta;delta/=2) sum += __shfl_down_sync(0xffffffff,sum,delta);
        if (!lane) out[i]=__float2half(sum/(channels/groups));
    }
}

// One thread per (sample, disparity, y, x) for groups of at most 32 channels: the coordinates are computed once for all
// groups and the reads of neighbouring x coalesce. The sum of a group follows the warp tree of `selective` (lane j holds
// channel j, shuffle-down by 16 .. 1), so the result is bit-identical.
extern "C" __global__ void selective_px(const half* left, const half* right, const float* disp, half* out,
        int groups, int channels, int d, int h, int w,
        int64_t lb, int64_t lc, int64_t ly, int64_t lx, int64_t rb, int64_t rc, int64_t ry, int64_t rx, int64_t count) {
    for (int64_t i = int64_t(blockIdx.x)*blockDim.x+threadIdx.x; i < count; i += int64_t(gridDim.x)*blockDim.x) {
        int x=i%w, y=(i/w)%h, z=(i/w/h)%d;
        int64_t b=i/w/h/d;
        float disparity=disp[i];
        int n=channels/groups;
        int64_t plane=int64_t(h)*w, base=(b*groups*d+z)*plane+int64_t(y)*w+x;
        bool ok=false;
        int x0=0, y0=0, x1=0, y1=0;
        float nw=0.f, ne=0.f, sw=0.f, se=0.f;
        if (isfinite(disparity) && x >= disparity) {
            float nx = __fmul_rn(x-disparity, 2.f/(w-1))-1.f, ny = __fmul_rn(float(y), 2.f/(h-1))-1.f;
            float px = ((nx+1.f)*w-1.f)*.5f, py = ((ny+1.f)*h-1.f)*.5f;
            if (px > -1.f && px < w && py > -1.f && py < h) {
                ok=true;
                x0=int(floorf(px)); y0=int(floorf(py)); x1=x0+1; y1=y0+1;
                nw=(x1-px)*(y1-py); ne=(px-x0)*(y1-py); sw=(x1-px)*(py-y0); se=(px-x0)*(py-y0);
            }
        }
        for (int g=0; g<groups; g++) {
            float v[32];
            #pragma unroll
            for (int j=0;j<32;j++) {
                float s=0.f;
                if (ok && j<n) {
                    int c=g*n+j;
                    const half* f=right+b*rb+c*rc;
                    float value=pixel(f,x0,y0,w,h,ry,rx)*nw;
                    value=fmaf(pixel(f,x1,y0,w,h,ry,rx),ne,value);
                    value=fmaf(pixel(f,x0,y1,w,h,ry,rx),sw,value);
                    value=fmaf(pixel(f,x1,y1,w,h,ry,rx),se,value);
                    s += __fmul_rn(value,__half2float(left[b*lb+c*lc+y*ly+x*lx]));
                }
                v[j]=s;
            }
            #pragma unroll
            for (int delta=16;delta;delta/=2) {
                #pragma unroll
                for (int j=0;j<delta;j++) v[j] += v[j+delta];
            }
            out[base+int64_t(g)*d*plane]=__float2half(v[0]/(channels/groups));
        }
    }
}

// `selective_px` for channels-last features (channel stride 1, groups of n % 4 == 0 channels, 8-byte aligned): the
// four corners and the left pixel load 4 channels per 8-byte read, the corner bounds are checked once per pixel.
// Same products, same order, same tree: bit-identical to `selective_px`.
__device__ __forceinline__ void load4(const half* p, bool ok, float* v) {
    if (!ok) { v[0]=v[1]=v[2]=v[3]=0.f; return; }
    uint2 u=*reinterpret_cast<const uint2*>(p);
    float2 a=__half22float2(*reinterpret_cast<const __half2*>(&u.x)), b=__half22float2(*reinterpret_cast<const __half2*>(&u.y));
    v[0]=a.x; v[1]=a.y; v[2]=b.x; v[3]=b.y;
}

extern "C" __global__ void selective_cl(const half* left, const half* right, const float* disp, half* out,
        int groups, int channels, int d, int h, int w,
        int64_t lb, int64_t lc, int64_t ly, int64_t lx, int64_t rb, int64_t rc, int64_t ry, int64_t rx, int64_t count) {
    for (int64_t i = int64_t(blockIdx.x)*blockDim.x+threadIdx.x; i < count; i += int64_t(gridDim.x)*blockDim.x) {
        int x=i%w, y=(i/w)%h, z=(i/w/h)%d;
        int64_t b=i/w/h/d;
        float disparity=disp[i];
        int n=channels/groups;
        int64_t plane=int64_t(h)*w, base=(b*groups*d+z)*plane+int64_t(y)*w+x;
        bool ok=false, k00=false, k10=false, k01=false, k11=false;
        int x0=0, y0=0;
        float nw=0.f, ne=0.f, sw=0.f, se=0.f;
        if (isfinite(disparity) && x >= disparity) {
            float nx = __fmul_rn(x-disparity, 2.f/(w-1))-1.f, ny = __fmul_rn(float(y), 2.f/(h-1))-1.f;
            float px = ((nx+1.f)*w-1.f)*.5f, py = ((ny+1.f)*h-1.f)*.5f;
            if (px > -1.f && px < w && py > -1.f && py < h) {
                ok=true;
                x0=int(floorf(px)); y0=int(floorf(py));
                int x1=x0+1, y1=y0+1;
                nw=(x1-px)*(y1-py); ne=(px-x0)*(y1-py); sw=(x1-px)*(py-y0); se=(px-x0)*(py-y0);
                bool bx0=x0>=0 && x0<w, bx1=x1>=0 && x1<w, by0=y0>=0 && y0<h, by1=y1>=0 && y1<h;
                k00=bx0&&by0; k10=bx1&&by0; k01=bx0&&by1; k11=bx1&&by1;
            }
        }
        const half* r00=right+b*rb+int64_t(y0)*ry+int64_t(x0)*rx;
        const half* lp=left+b*lb+int64_t(y)*ly+int64_t(x)*lx;
        for (int g=0; g<groups; g++) {
            float v[32];
            #pragma unroll
            for (int j=0;j<32;j+=4) {
                float c00[4], c10[4], c01[4], c11[4], l[4];
                bool on=ok && j<n;
                int c=g*n+j;
                load4(r00+c, on&&k00, c00);
                load4(r00+rx+c, on&&k10, c10);
                load4(r00+ry+c, on&&k01, c01);
                load4(r00+ry+rx+c, on&&k11, c11);
                load4(lp+c, on, l);
                #pragma unroll
                for (int t=0;t<4;t++) {
                    float s=0.f;
                    if (on) {
                        float value=c00[t]*nw;
                        value=fmaf(c10[t],ne,value);
                        value=fmaf(c01[t],sw,value);
                        value=fmaf(c11[t],se,value);
                        s += __fmul_rn(value,l[t]);
                    }
                    v[j+t]=s;
                }
            }
            #pragma unroll
            for (int delta=16;delta;delta/=2) {
                #pragma unroll
                for (int j=0;j<delta;j++) v[j] += v[j+delta];
            }
            out[base+int64_t(g)*d*plane]=__float2half(v[0]/(channels/groups));
        }
    }
}

// RT-MonSter++ feature error: out = warp(right, disp) - left, written as fp16 into a channels-last slice. Same
// arithmetic as the fp32 path (`warp`: grid x = 2 ((x - disp) / (w - 1)) - 1, y = 2 (y / (h - 1)) - 1, grid_sample
// bilinear, border padding, align_corners=false; then the fp32 subtraction rounded to fp16). right / left: fp16
// channels-last contiguous [B, H, W, C]; disp fp32 [B, 1, H, W]; out: pixel stride ostride (elements); one thread
// per (pixel, 8 channels), C % 8 == 0.
__device__ __forceinline__ void add8(float* acc, const half* p, bool ok, float wgt) {
    if (!ok) return;
    uint4 u = *reinterpret_cast<const uint4*>(p);
    const __half2* h2 = reinterpret_cast<const __half2*>(&u);
    #pragma unroll
    for (int t = 0; t < 4; t++) {
        float2 f = __half22float2(h2[t]);
        acc[2*t] = fmaf(f.x, wgt, acc[2*t]);
        acc[2*t+1] = fmaf(f.y, wgt, acc[2*t+1]);
    }
}

extern "C" __global__ void warp_sub(const half* __restrict__ right, const half* __restrict__ left,
        const float* __restrict__ disp, half* out, int ostride, int C, int h, int w, int64_t count) {
    int c8 = C / 8;
    for (int64_t i = int64_t(blockIdx.x)*blockDim.x+threadIdx.x; i < count; i += int64_t(gridDim.x)*blockDim.x) {
        int q = int(i % c8);
        int64_t p = i / c8;
        int x = int(p % w), y = int((p / w) % h);
        int64_t b = p / (int64_t(w) * h);
        float gx = __fsub_rn(__fmul_rn(2.f, __fdiv_rn(__fsub_rn(float(x), disp[p]), float(w - 1))), 1.f);
        float gy = __fsub_rn(__fmul_rn(2.f, __fdiv_rn(float(y), float(h - 1))), 1.f);
        float ix = ((gx + 1.f) * w - 1.f) / 2.f, iy = ((gy + 1.f) * h - 1.f) / 2.f;
        ix = fminf(float(w - 1), fmaxf(ix, 0.f));
        iy = fminf(float(h - 1), fmaxf(iy, 0.f));
        int x0 = int(floorf(ix)), y0 = int(floorf(iy)), x1 = x0 + 1, y1 = y0 + 1;
        float nw = (x1 - ix) * (y1 - iy), ne = (ix - x0) * (y1 - iy), sw = (x1 - ix) * (iy - y0),
              se = (ix - x0) * (iy - y0);
        bool bx1 = x1 < w, by1 = y1 < h;
        const half* r0 = right + ((b * h + y0) * w + x0) * C + q * 8;
        int64_t ry = int64_t(w) * C;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        add8(acc, r0, true, nw);
        add8(acc, r0 + C, bx1, ne);
        add8(acc, r0 + ry, by1, sw);
        add8(acc, r0 + ry + C, bx1 && by1, se);
        uint4 lu = *reinterpret_cast<const uint4*>(left + p * C + q * 8);
        const __half2* l2 = reinterpret_cast<const __half2*>(&lu);
        uint4 o;
        __half2* o2 = reinterpret_cast<__half2*>(&o);
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            float2 l = __half22float2(l2[t]);
            o2[t] = __floats2half2_rn(acc[2*t] - l.x, acc[2*t+1] - l.y);
        }
        *reinterpret_cast<uint4*>(out + p * ostride + q * 8) = o;
    }
}
