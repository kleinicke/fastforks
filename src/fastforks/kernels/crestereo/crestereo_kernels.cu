// CREStereo max-path kernels (size-independent; built into one cubin per target by tools/build_kernels.py).
// Origin: our CREStereo fast path (exp 003 pinned/CREStereo ad18c8c, nets/cre_kernels.cu: agcl_corr); flow_pack new.
#include <cuda_fp16.h>
#include <stdint.h>

__device__ __forceinline__ void unpack(const __half* p, float (&f)[8]) {
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
    for (int k = 0; k < 4; k++) { const float2 t = __half22float2(h[k]); f[2 * k] = t.x; f[2 * k + 1] = t.y; }
}

// 8 channels of R at (sx, sy): bilinear, zero outside, == grid_sample align_corners=True.
__device__ __forceinline__ void sample(const __half* R, int H, int W, float sx, float sy, float (&acc)[8]) {
    const float x0f = floorf(sx), y0f = floorf(sy);
    const int x0 = (int)x0f, y0 = (int)y0f;
    const float ax = sx - x0f, ay = sy - y0f;
#pragma unroll
    for (int k = 0; k < 8; k++) acc[k] = 0.f;
#pragma unroll
    for (int t = 0; t < 4; t++) {
        const int xx = x0 + (t & 1), yy = y0 + (t >> 1);
        const float wgt = ((t & 1) ? ax : 1.f - ax) * ((t >> 1) ? ay : 1.f - ay);
        if (xx < 0 || xx >= W || yy < 0 || yy >= H) continue;
        float f[8];
        unpack(R + ((long long)yy * W + xx) * 256, f);
#pragma unroll
        for (int k = 0; k < 8; k++) acc[k] += wgt * f[k];
    }
}

// The products of this lane's 8 channels.
__device__ __forceinline__ float dot(const float (&a)[8], const float (&b)[8]) {
    float d = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) d += a[k] * b[k];
    return d;
}

// Sums d over the 8 lanes of a group (64 channels) and writes their means to channels g*9 + o; channels 36 ... ocs-1 are zero.
// Lane g*8 + j ends with the sum for o = j, so a step only passes on the half its partner needs; j = 0 also has o = 8.
__device__ __forceinline__ void write(__half* op, float (&d)[9], int lane, int ocs) {
    const int g = lane >> 3, j = lane & 7;
#pragma unroll
    for (int half = 4; half; half >>= 1) {
#pragma unroll
        for (int o = 0; o < half; o++) {
            const float mine = j & half ? d[o + half] : d[o], other = j & half ? d[o] : d[o + half];
            d[o] = mine + __shfl_xor_sync(0xffffffff, other, half);
        }
        d[8] += __shfl_xor_sync(0xffffffff, d[8], half);
    }
    op[g * 9 + j] = __float2half(d[0] * (1.f / 64.f));
    if (j == 0) op[g * 9 + 8] = __float2half(d[8] * (1.f / 64.f));
    for (int c = 36 + lane; c < ocs; c += 32) op[c] = __float2half(0.f);
}

// Fused AGCL correlation of the left features with the warped right ones: each of the 4 channel groups (64 ch) with 9 neighbours
// o (3x3 or 1x9). L, R: fp16 NHWC [N, H, W, 256]; flow fp32 NCHW [N, 2, H, W]; out fp16 NHWC [N, H, W, ocs]; a lane has 8 channels.
//
// corr(p, o) = <L[p], R(p + flow(p) + o + extra(p, o))>/64 (upstream corr_att_offset); extra fp32 NCHW [N, 18, H, W] (o-major, x/y).
// One warp per pixel.
extern "C" __global__ void agcl_corr_offset(const __half* __restrict__ L, const __half* __restrict__ R,
                                            const float* __restrict__ flow, const float* __restrict__ extra,
                                            __half* __restrict__ out, int N, int H, int W, int ocs, int small_patch) {
    const int lane = threadIdx.x & 31;
    const long long nwarps = (long long)gridDim.x * (blockDim.x >> 5);
    const long long P = (long long)N * H * W;
    const long long HW = (long long)H * W;
    for (long long p = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); p < P; p += nwarps) {
        const int n = (int)(p / HW);
        const int rem = (int)(p - (long long)n * HW);
        const int y = rem / W, x = rem - y * W;
        float lf[8], acc[8], d[9];
        unpack(L + p * 256 + lane * 8, lf);
        const float* fx = flow + (long long)n * 2 * HW;
        const float* fy = fx + HW;
        const float* e = extra + (long long)n * 18 * HW + rem;
#pragma unroll
        for (int o = 0; o < 9; o++) {
            const int dy = small_patch ? o / 3 - 1 : 0, dx = small_patch ? o % 3 - 1 : o - 4;
            const float sx = x + fx[rem] + dx + e[(2 * o) * HW], sy = y + fy[rem] + dy + e[(2 * o + 1) * HW];
            sample(R + (long long)n * HW * 256 + lane * 8, H, W, sx, sy, acc);
            d[o] = dot(lf, acc);
        }
        write(out + p * ocs, d, lane, ocs);
    }
}

// corr(p, o) = <L[p], warp(R)[clamp(p + o)]>/64, warp(R)[q] = R(q + flow(q)) (upstream corr_iter). A block takes 8 pixels of a row, a
// warp each: together they warp the 16 or 3 x 10 pixels of R their windows cover, once each, into shared memory (30 KB).
extern "C" __global__ void agcl_corr_iter(const __half* __restrict__ L, const __half* __restrict__ R,
                                          const float* __restrict__ flow, __half* __restrict__ out, int H, int W, int ocs,
                                          int small_patch) {
    __shared__ float4 warped[30][2][32];
    const int lane = threadIdx.x & 31, i = threadIdx.x >> 5;
    const long long HW = (long long)H * W, n = blockIdx.z;
    const int y = blockIdx.y, x0 = blockIdx.x * 8;
    const int wide = small_patch ? 10 : 16, count = small_patch ? 30 : 16;
    const float* fx = flow + n * 2 * HW;
    const float* fy = fx + HW;
    float v[8];
    for (int t = i; t < count; t += 8) {
        const int qx = min(max(x0 + t % wide - (small_patch ? 1 : 4), 0), W - 1);
        const int qy = small_patch ? min(max(y + t / wide - 1, 0), H - 1) : y;
        const long long q = (long long)qy * W + qx;
        sample(R + n * HW * 256 + lane * 8, H, W, qx + fx[q], qy + fy[q], v);
        warped[t][0][lane] = make_float4(v[0], v[1], v[2], v[3]);
        warped[t][1][lane] = make_float4(v[4], v[5], v[6], v[7]);
    }
    __syncthreads();
    if (x0 + i >= W) return;
    const long long p = (n * H + y) * W + x0 + i;
    float lf[8], d[9];
    unpack(L + p * 256 + lane * 8, lf);
#pragma unroll
    for (int o = 0; o < 9; o++) {
        const int t = small_patch ? o / 3 * 10 + i + o % 3 : i + o;
        const float4 a = warped[t][0][lane], b = warped[t][1][lane];
        const float w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        d[o] = dot(lf, w);
    }
    write(out + p * ocs, d, lane, ocs);
}

// Flow into the update block's fp16 inputs, one pass: flow fp32 NCHW [N, 2, H, W] ->
//   f8  fp16 NHWC [N, H, W, 8]: (fx, fy, 0, ..., 0)   (the convf1 input, padded to 8 channels)
//   hx / rhx fp16 NHWC rows of `cs` channels: channels cs-2, cs-1 = (fx, fy)   (motion features' flow tail)
// Null destinations are skipped.
extern "C" __global__ void flow_pack(const float* __restrict__ flow, __half* __restrict__ f8, __half* __restrict__ hx,
                                     __half* __restrict__ rhx, int N, int HW, int cs) {
    const long long P = (long long)N * HW;
    for (long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x; p < P; p += (long long)gridDim.x * blockDim.x) {
        const long long n = p / HW, q = p - n * HW;
        const __half2 v = __floats2half2_rn(flow[(2 * n) * HW + q], flow[(2 * n + 1) * HW + q]);
        if (f8 != nullptr) {
            uint4 o = make_uint4(0, 0, 0, 0);
            o.x = *reinterpret_cast<const uint32_t*>(&v);
            *reinterpret_cast<uint4*>(f8 + p * 8) = o;
        }
        if (hx != nullptr) *reinterpret_cast<__half2*>(hx + p * cs + cs - 2) = v;
        if (rhx != nullptr) *reinterpret_cast<__half2*>(rhx + p * cs + cs - 2) = v;
    }
}
