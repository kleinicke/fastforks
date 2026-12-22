#include <cuda_fp16.h>
#include <stdint.h>

__device__ __forceinline__ uint2 warp4(const half* a, const half* b, const half* c, const half* d,
                                       float wa, float wb, float wc, float wd) {
    uint2 va = *reinterpret_cast<const uint2*>(a);
    uint2 vb = *reinterpret_cast<const uint2*>(b);
    uint2 vc = *reinterpret_cast<const uint2*>(c);
    uint2 vd = *reinterpret_cast<const uint2*>(d);
    uint2 result;
    const half* x0 = reinterpret_cast<const half*>(&va);
    const half* x1 = reinterpret_cast<const half*>(&vb);
    const half* x2 = reinterpret_cast<const half*>(&vc);
    const half* x3 = reinterpret_cast<const half*>(&vd);
    half* out = reinterpret_cast<half*>(&result);
    #pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
        float v = wa * float(x0[lane]);
        v = fmaf(wb, float(x1[lane]), v);
        v = fmaf(wc, float(x2[lane]), v);
        out[lane] = __float2half_rn(fmaf(wd, float(x3[lane]), v));
    }
    return result;
}

// Reproduce the rounded normalized grid before unnormalizing it. Simply
// adding the flow to the integer coordinate diverges at large image widths.
__device__ __forceinline__ float coordinate(int index, int size, float flow) {
    if (size == 1) return 0.f;
    float step = 2.f / (size - 1);
    float base = index < size / 2 ? fmaf(step, index, -1.f) : fmaf(-step, size - index - 1, 1.f);
    float grid = __fadd_rn(base, __fmul_rn(flow, step));
    return fminf(fmaxf(((grid + 1.f) * .5f) * (size - 1), 0.f), float(size - 1));
}

// Both source frames have the same strides. The output can be two consecutive
// frames or two adjacent channel groups in one convolution input.
template <typename T, int Pack>
__device__ void warp_pair(const T* first, const T* second, const float* flow, T* out,
        int batch, int channels, int height, int width, int64_t sn, int64_t sc, int64_t sh, int64_t sw,
        int64_t fn, int64_t fc, int64_t fh, int64_t fw, int out_channels, int64_t right_offset) {
    // One block spans adjacent channels/pixels of a row. The row and batch
    // indices come from the grid; only the within-row index needs division.
    unsigned int channel_x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int x = channel_x / unsigned(channels / Pack);
    if (x >= unsigned(width)) return;
    int c = (channel_x % unsigned(channels / Pack)) * Pack;
    for (int pair_n = blockIdx.z; pair_n < 2 * batch; pair_n += gridDim.z) {
        bool right = pair_n >= batch;
        int n = right ? pair_n - batch : pair_n;
        for (int y = blockIdx.y; y < height; y += gridDim.y) {
            T* row = out + (right ? right_offset : 0) + (int64_t(n) * height + y) * width * out_channels;
            const float* f = flow + n * fn + (right ? 2 * fc : 0) + y * fh + x * fw;
            float u = coordinate(x, width, f[0]), v = coordinate(y, height, f[fc]);
            int x0 = int(u), y0 = int(v), x1 = min(x0 + 1, width - 1), y1 = min(y0 + 1, height - 1);
            float l = (x0 + 1) - u, r = u - x0, t = (y0 + 1) - v, b = v - y0;
            const T* s = (right ? second : first) + n * sn + c * sc;
            T* dst = row + int64_t(x) * out_channels + c;
            if constexpr (Pack == 4) {
                *reinterpret_cast<uint2*>(dst) =
                    warp4(s + y0 * sh + x0 * sw, s + y0 * sh + x1 * sw, s + y1 * sh + x0 * sw,
                          s + y1 * sh + x1 * sw, l * t, r * t, l * b, r * b);
            } else {
                float value = (l * t) * float(s[y0 * sh + x0 * sw]);
                value = fmaf(r * t, float(s[y0 * sh + x1 * sw]), value);
                value = fmaf(l * b, float(s[y1 * sh + x0 * sw]), value);
                *dst = T(fmaf(r * b, float(s[y1 * sh + x1 * sw]), value));
            }
        }
    }
}

#define WARP_ARGS(T) const T* a, const T* b, const float* f, T* o, int n, int c, int h, int w, \
    int64_t sn, int64_t sc, int64_t sh, int64_t sw, int64_t fn, int64_t fc, int64_t fh, int64_t fw, \
    int oc, int64_t right_offset
extern "C" __global__ void warp_f32(WARP_ARGS(float)) {
    warp_pair<float, 1>(a, b, f, o, n, c, h, w, sn, sc, sh, sw, fn, fc, fh, fw, oc, right_offset);
}
extern "C" __global__ void warp_f16(WARP_ARGS(half)) {
    warp_pair<half, 1>(a, b, f, o, n, c, h, w, sn, sc, sh, sw, fn, fc, fh, fw, oc, right_offset);
}
extern "C" __global__ void warp_f16x4(WARP_ARGS(half)) {
    warp_pair<half, 4>(a, b, f, o, n, c, h, w, sn, sc, sh, sw, fn, fc, fh, fw, oc, right_offset);
}

template <typename T, int Pack>
__device__ void warp_write(const T* image, const float* flow, half* out, int n, int c, int h, int w,
                           int y0, int rows, int64_t sn, int64_t sc, int64_t sh, int64_t sw,
                           int64_t fn, int64_t fc, int64_t fh, int64_t fw,
                           int64_t on, int64_t oh, int64_t ow) {
    unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    int x = index / unsigned(c / Pack), channel = (index % unsigned(c / Pack)) * Pack;
    if (x >= w) return;
    for (int b = blockIdx.z; b < n; b += gridDim.z) {
        const T* src = image + b * sn + channel * sc;
        for (int row = blockIdx.y; row < rows; row += gridDim.y) {
            int y = y0 + row;
            const float* f = flow + b * fn + y * fh + x * fw;
            float u = coordinate(x, w, f[0]), v = coordinate(y, h, f[fc]);
            int xlo = int(u), ylo = int(v), xhi = min(xlo + 1, w - 1), yhi = min(ylo + 1, h - 1);
            float l = (xlo + 1) - u, r = u - xlo, t = (ylo + 1) - v, bot = v - ylo;
            half* dst = out + b * on + row * oh + x * ow + channel;
            if constexpr (Pack == 4) {
                *reinterpret_cast<uint2*>(dst) =
                    warp4(src + ylo * sh + xlo * sw, src + ylo * sh + xhi * sw, src + yhi * sh + xlo * sw,
                          src + yhi * sh + xhi * sw, l * t, r * t, l * bot, r * bot);
            } else {
                float value = (l * t) * float(src[ylo * sh + xlo * sw]);
                value = fmaf(r * t, float(src[ylo * sh + xhi * sw]), value);
                value = fmaf(l * bot, float(src[yhi * sh + xlo * sw]), value);
                *dst = __float2half_rn(fmaf(r * bot, float(src[yhi * sh + xhi * sw]), value));
            }
        }
    }
}

#define WRITE_ARGS(T) const T* im, const float* f, half* o, int n, int c, int h, int w, int y0, int rows, \
    int64_t sn, int64_t sc, int64_t sh, int64_t sw, int64_t fn, int64_t fc, int64_t fh, int64_t fw, \
    int64_t on, int64_t oh, int64_t ow
extern "C" __global__ void warp_write_f16(WRITE_ARGS(half)) {
    warp_write<half, 1>(im, f, o, n, c, h, w, y0, rows, sn, sc, sh, sw, fn, fc, fh, fw, on, oh, ow);
}
extern "C" __global__ void warp_write_f32(WRITE_ARGS(float)) {
    warp_write<float, 1>(im, f, o, n, c, h, w, y0, rows, sn, sc, sh, sw, fn, fc, fh, fw, on, oh, ow);
}
extern "C" __global__ void warp_write_f16x4(WRITE_ARGS(half)) {
    warp_write<half, 4>(im, f, o, n, c, h, w, y0, rows, sn, sc, sh, sw, fn, fc, fh, fw, on, oh, ow);
}

// Coarse-to-fine flow blocks (RIFE's IFNet). `frames` is channels-last [2N, H, W, 8]: the first frames, then the second
// ones, seven lanes of image and features. A block at 1 / s of the image (s = 1 << shift) predicts, channels-last
// [N, H / s, W / s, 16], the flow (x, y to the first frame, x, y to the second) in units of s, a mask and 8 features.
// The flow between blocks is never stored: it is the sum of the predictions so far, each resized bilinearly
// (half-pixel centers) from its own scale, evaluated at the pixels a block reads.

template <int Lanes>
__device__ __forceinline__ void read_taps(const half* a, const half* b, const half* c, const half* d,
                                          float wa, float wb, float wc, float wd, float* value) {
    #pragma unroll
    for (int first = 0; first < Lanes; first += 4) {
        uint2 va = *reinterpret_cast<const uint2*>(a + first), vb = *reinterpret_cast<const uint2*>(b + first);
        uint2 vc = *reinterpret_cast<const uint2*>(c + first), vd = *reinterpret_cast<const uint2*>(d + first);
        const half* x0 = reinterpret_cast<const half*>(&va);
        const half* x1 = reinterpret_cast<const half*>(&vb);
        const half* x2 = reinterpret_cast<const half*>(&vc);
        const half* x3 = reinterpret_cast<const half*>(&vd);
        #pragma unroll
        for (int lane = 0; lane < 4; ++lane) {
            if (first + lane >= Lanes) break;
            float v = wa * float(x0[lane]);
            v = fmaf(wb, float(x1[lane]), v);
            v = fmaf(wc, float(x2[lane]), v);
            value[first + lane] = fmaf(wd, float(x3[lane]), v);
        }
    }
}

template <int Lanes>
__device__ __forceinline__ void read_prediction(const half* map, int shift, int n, int y, int x, int height, int width,
                                                float* value) {
    int rows = height >> shift, columns = width >> shift;
    float inverse = 1.f / float(1 << shift);
    float v = fmaxf((y + .5f) * inverse - .5f, 0.f), u = fmaxf((x + .5f) * inverse - .5f, 0.f);
    int y0 = int(v), x0 = int(u), y1 = min(y0 + 1, rows - 1), x1 = min(x0 + 1, columns - 1);
    float bot = v - y0, r = u - x0, t = 1.f - bot, l = 1.f - r;
    const half* upper = map + (int64_t(n) * rows + y0) * columns * 16;
    const half* lower = map + (int64_t(n) * rows + y1) * columns * 16;
    read_taps<Lanes>(upper + x0 * 16, upper + x1 * 16, lower + x0 * 16, lower + x1 * 16, t * l, t * r, bot * l, bot * r,
                     value);
}

__device__ __forceinline__ void add_flow(const half* map, int shift, int n, int y, int x, int height, int width,
                                         float* flow) {
    if (!map) return;
    float part[4];
    read_prediction<4>(map, shift, n, y, x, height, width, part);
    #pragma unroll
    for (int i = 0; i < 4; ++i) flow[i] = fmaf(part[i], float(1 << shift), flow[i]);
}

// `frame` [H, W, 8] at (u, v) inside the image.
template <int Lanes>
__device__ __forceinline__ void read_frame(const half* frame, float u, float v, int height, int width, float* value) {
    int x0 = int(u), y0 = int(v), x1 = min(x0 + 1, width - 1), y1 = min(y0 + 1, height - 1);
    float l = (x0 + 1) - u, r = u - x0, t = (y0 + 1) - v, bot = v - y0;
    const half* upper = frame + int64_t(y0) * width * 8;
    const half* lower = frame + int64_t(y1) * width * 8;
    read_taps<Lanes>(upper + x0 * 8, upper + x1 * 8, lower + x0 * 8, lower + x1 * 8, l * t, r * t, l * bot, r * bot,
                     value);
}

__device__ __forceinline__ void write_lanes(half* out, const float* value) {
    uint4 packed;
    half* lanes = reinterpret_cast<half*>(&packed);
    #pragma unroll
    for (int i = 0; i < 8; ++i) lanes[i] = __float2half_rn(value[i]);
    *reinterpret_cast<uint4*>(out) = packed;
}

// A block's input at 1 / s, 32 lanes: the first frame warped (7) and the time, the second frame warped (7) and the mask,
// the features, the flow in units of s, 4 zeros. A bilinear downscale by an even s reads the 2 x 2 pixels around each
// output pixel (Span 2). The first block has no prediction yet: the first 16 lanes, not warped, zero as the mask.
template <int Span>
__device__ void flow_input(const half* frames, const half* time, half* out, const half* newest, const half* older,
                           const half* older2, const half* older3, int n, int h, int w, int shift, int s0, int s1,
                           int s2, int s3) {
    int ox = blockIdx.x * blockDim.x + threadIdx.x, oy = blockIdx.y * blockDim.y + threadIdx.y;
    int rows = h >> shift, columns = w >> shift, lanes = newest ? 32 : 16;
    if (ox >= columns || oy >= rows) return;
    int64_t frame = int64_t(h) * w * 8;
    float mean = 1.f / (Span * Span);
    for (int b = blockIdx.z; b < n; b += gridDim.z) {
        float left[8] = {}, right[8] = {}, state[9] = {}, motion[4] = {};
        #pragma unroll
        for (int point = 0; point < Span * Span; ++point) {
            int y = oy, x = ox;
            if (Span == 2) {
                int corner = (1 << shift >> 1) - 1;
                y = (oy << shift) + corner + point / 2;
                x = (ox << shift) + corner + point % 2;
            }
            float u0 = x, v0 = y, u1 = x, v1 = y;
            if (newest) {
                float map[13], flow[4];
                read_prediction<13>(newest, s0, b, y, x, h, w, map);
                #pragma unroll
                for (int i = 0; i < 4; ++i) flow[i] = map[i] * float(1 << s0);
                add_flow(older, s1, b, y, x, h, w, flow);
                add_flow(older2, s2, b, y, x, h, w, flow);
                add_flow(older3, s3, b, y, x, h, w, flow);
                #pragma unroll
                for (int i = 0; i < 9; ++i) state[i] += map[4 + i];
                #pragma unroll
                for (int i = 0; i < 4; ++i) motion[i] += flow[i];
                u0 = coordinate(x, w, flow[0]), v0 = coordinate(y, h, flow[1]);
                u1 = coordinate(x, w, flow[2]), v1 = coordinate(y, h, flow[3]);
            }
            float side[7];
            read_frame<7>(frames + b * frame, u0, v0, h, w, side);
            #pragma unroll
            for (int i = 0; i < 7; ++i) left[i] += side[i];
            read_frame<7>(frames + (n + b) * frame, u1, v1, h, w, side);
            #pragma unroll
            for (int i = 0; i < 7; ++i) right[i] += side[i];
        }
        #pragma unroll
        for (int i = 0; i < 7; ++i) left[i] *= mean, right[i] *= mean;
        left[7] = float(time[b]);
        right[7] = state[0] * mean;
        half* pixel = out + ((int64_t(b) * rows + oy) * columns + ox) * lanes;
        write_lanes(pixel, left);
        write_lanes(pixel + 8, right);
        if (newest) {
            #pragma unroll
            for (int i = 1; i < 9; ++i) state[i] *= mean;
            float tail[8] = {};
            #pragma unroll
            for (int i = 0; i < 4; ++i) tail[i] = motion[i] * mean / float(1 << shift);
            write_lanes(pixel + 16, state + 1);
            write_lanes(pixel + 24, tail);
        }
    }
}

extern "C" __global__ void flow_input1(const half* frames, const half* time, half* out, const half* newest,
        const half* older, const half* older2, const half* older3, int n, int h, int w, int shift, int s0, int s1,
        int s2, int s3) {
    flow_input<1>(frames, time, out, newest, older, older2, older3, n, h, w, shift, s0, s1, s2, s3);
}
extern "C" __global__ void flow_input2(const half* frames, const half* time, half* out, const half* newest,
        const half* older, const half* older2, const half* older3, int n, int h, int w, int shift, int s0, int s1,
        int s2, int s3) {
    flow_input<2>(frames, time, out, newest, older, older2, older3, n, h, w, shift, s0, s1, s2, s3);
}

// Channel 0 of the prediction at (y, x) in `z`, the 2x2 parity convolution [N, H / 4 + 1, W / 4 + 1, 4 * 52] of the
// block's stride-2 transposed convolution (52 = 13 channels before a 2 x 2 pixel shuffle); the next one is 4 further.
__device__ __forceinline__ const half* shuffled(const half* z, int n, int y, int x, int height, int width) {
    int a = (y >> 1) & 1, b = (x >> 1) & 1;
    int64_t row = int64_t(n) * (height / 4 + 1) + (y >> 2) + a;
    return z + (row * (width / 4 + 1) + (x >> 2) + b) * 208 + (2 * a + b) * 52 + 2 * (y & 1) + (x & 1);
}

extern "C" __global__ void flow_prediction(const half* z, half* out, int n, int h, int w) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    for (int b = blockIdx.z; b < n; b += gridDim.z) {
        const half* src = shuffled(z, b, y, x, h, w);
        uint4 packed[2] = {};
        half* lanes = reinterpret_cast<half*>(packed);
        #pragma unroll
        for (int i = 0; i < 13; ++i) lanes[i] = src[4 * i];
        uint4* dst = reinterpret_cast<uint4*>(out + ((int64_t(b) * h + y) * w + x) * 16);
        dst[0] = packed[0];
        dst[1] = packed[1];
    }
}

// Both frames warped by the final flow (the full-resolution block's prediction in `z` plus the earlier ones) and
// blended by its mask, NCHW.
extern "C" __global__ void flow_blend(const half* frames, const half* z, half* out, const half* map0, const half* map1,
        const half* map2, const half* map3, int n, int h, int w, int s0, int s1, int s2, int s3) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int64_t plane = int64_t(h) * w;
    for (int b = blockIdx.z; b < n; b += gridDim.z) {
        const half* src = shuffled(z, b, y, x, h, w);
        float flow[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) flow[i] = float(src[4 * i]);
        float weight = 1.f / (1.f + expf(-float(src[16])));
        add_flow(map0, s0, b, y, x, h, w, flow);
        add_flow(map1, s1, b, y, x, h, w, flow);
        add_flow(map2, s2, b, y, x, h, w, flow);
        add_flow(map3, s3, b, y, x, h, w, flow);
        float left[3], right[3];
        read_frame<3>(frames + b * plane * 8, coordinate(x, w, flow[0]), coordinate(y, h, flow[1]), h, w, left);
        read_frame<3>(frames + (n + b) * plane * 8, coordinate(x, w, flow[2]), coordinate(y, h, flow[3]), h, w, right);
        #pragma unroll
        for (int i = 0; i < 3; ++i)
            out[(int64_t(b) * 3 + i) * plane + int64_t(y) * w + x] =
                __float2half_rn(fmaf(weight, left[i] - right[i], right[i]));
    }
}
