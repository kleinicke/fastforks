// The two ends of sliding-window segmentation with a ViT and a linear head (`mmseg`'s `slide_inference`), one pass each:
//
//   patches   image -> bilinear resize -> crops at the window starts -> zero padding -> normalised patch rows of a flattened conv
//   labels    patch scores of all windows -> resize to the crop -> mean where windows overlap -> resize to the image -> argmax
//   logits    the same without the argmax
//
// Every step between the patch scores and the image is linear and separable, so an output pixel is one weighted sum
// sum_v wy[v] sum_u wx[u] score[v, u] over a few source tokens; the host tabulates tokens and weights (`__init__.py`). The sums are
// fp32, in the same order in `labels` and `logits`: the labels are exactly the argmax of the logits.
#include <cuda_fp16.h>
#include <stdint.h>

#define DEVICE __device__ __forceinline__

// ---------------------------------------------------------------- patches
struct Tap {  // of an output row / column: the two source rows / columns, the weight of the second; a < 0: padding
    int a, b;
    float w;
    int unused;
};

struct Normalise {
    float mul[3], add[3];
};

template <typename T>
DEVICE float bilinear(const T* p, long long ra, long long rb, float wy, const Tap& x) {
    const float a = (float)p[ra + x.a], b = (float)p[ra + x.b], c = (float)p[rb + x.a], d = (float)p[rb + x.b];
    const float top = fmaf(x.w, b, (1.f - x.w) * a), low = fmaf(x.w, d, (1.f - x.w) * c);
    return fmaf(wy, low, (1.f - wy) * top);
}

// rows: [windows * B, 1 + gh * gw, stride]: row 0 (the class token) zero, then per token the 3 x p x p values, then zeros up to `stride`.
// One thread per line of a patch.
extern "C" __global__ void __launch_bounds__(256) patches(const void* image, __half* rows, const Tap* xs, const Tap* ys, int B, int H,
                                                          int W, int wx, int gh, int gw, int p, int stride, int levels, long long total,
                                                          Normalise norm) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int lines = 3 * p, tokens = 1 + gh * gw;
    const int line = int(i % lines), c = line / p;
    const long long row = i / lines;
    const int token = int(row % tokens) - 1, image_window = int(row / tokens), window = image_window / B, b = image_window % B;
    __half2* out = reinterpret_cast<__half2*>(rows + row * stride + line * p);
    const __half2 zero = __float2half2_rn(0.f);
    if (line == lines - 1)
        for (int k = p * lines / 2; k < stride / 2; ++k) reinterpret_cast<__half2*>(rows + row * stride)[k] = zero;
    const Tap y = token < 0 ? Tap{-1, -1, 0.f, 0} : ys[(window / wx) * gh * p + token / gw * p + line % p];
    if (y.a < 0) {
        for (int k = 0; k < p / 2; ++k) out[k] = zero;
        return;
    }
    const Tap* x = xs + ((window % wx) * gw + token % gw) * p;
    const long long plane = ((long long)b * 3 + c) * H * W, ra = plane + (long long)y.a * W, rb = plane + (long long)y.b * W;
    const float mul = norm.mul[c], add = norm.add[c];
    for (int k = 0; k < p; k += 2) {
        float v[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const Tap t = x[k + j];
            if (t.a < 0) v[j] = 0.f;
            else v[j] = fmaf(levels ? bilinear((const uint8_t*)image, ra, rb, y.w, t) : bilinear((const float*)image, ra, rb, y.w, t), mul, add);
        }
        out[k / 2] = __floats2half2_rn(v[0], v[1]);
    }
}

// ---------------------------------------------------------------- labels / logits
struct Maps {
    const __half* scores;  // [windows * B, tokens, stride]
    const int *xo, *yo;    // per tile column / row its nx / ny source tokens (offsets that add up; the image's b * tokens on top)
    const float *xw, *yw;  // [W, nx], [H, ny]: every pixel's weights of its tile's tokens
    int B, H, W, nx, ny, tw, th, classes, stride, tokens;
};

DEVICE bool better(float v, float best) { return !(v <= best) && !isnan(best); }  // `argmax`: the first of the largest, NaN wins

// One block per tile of tw x th pixels. All scores of the tile's nx * ny tokens go to shared memory. `Argmax`: a pixel is a convex
// combination of them, so a class whose largest score is below another class's smallest cannot win: mostly one class is left.
template <bool Argmax>
DEVICE void upsample(const Maps& m, void* out) {
    extern __shared__ __align__(16) char smem[];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int across = (m.W + m.tw - 1) / m.tw, down = (m.H + m.th - 1) / m.th;
    const int tx = blockIdx.x % across, ty = blockIdx.x / across % down, b = blockIdx.x / across / down;
    const int S = m.nx * m.ny, pairs = m.stride / 2, quads = m.stride / 8;
    __half2* v = reinterpret_cast<__half2*>(smem);  // [S, pairs]
    float* wx = reinterpret_cast<float*>(v + S * pairs);  // [tw, nx], then wy [th, ny]
    float* wy = wx + m.tw * m.nx;
    float2* top = reinterpret_cast<float2*>(wy + m.th * m.ny + (m.tw * m.nx + m.th * m.ny) % 2);  // [8]
    unsigned* mask = reinterpret_cast<unsigned*>(top + 8);  // [ceil(pairs / 32), 2]
    for (int i = t; i < S * quads; i += 256) {
        const int k = i / quads, q = i % quads;
        const long long token = (long long)m.xo[tx * m.nx + k % m.nx] + m.yo[ty * m.ny + k / m.nx] + (long long)b * m.tokens;
        reinterpret_cast<uint4*>(v + k * pairs)[q] = *reinterpret_cast<const uint4*>(m.scores + token * m.stride + 8 * q);
    }
    for (int i = t; i < m.tw * m.nx; i += 256) wx[i] = tx * m.tw + i / m.nx < m.W ? m.xw[(tx * m.tw) * m.nx + i] : 0.f;
    for (int i = t; i < m.th * m.ny; i += 256) wy[i] = ty * m.th + i / m.ny < m.H ? m.yw[(ty * m.th) * m.ny + i] : 0.f;
    __syncthreads();
    const int px = t % m.tw, py = t / m.tw, x = tx * m.tw + px, y = ty * m.th + py;
    const bool inside = py < m.th && x < m.W && y < m.H;
    const auto sum = [&](int pair) {  // the pixel's scores of two classes
        float2 r = {0.f, 0.f};
        for (int j = 0; j < m.ny; ++j) {
            float2 h = {0.f, 0.f};
            for (int i = 0; i < m.nx; ++i) {
                const float2 s = __half22float2(v[(j * m.nx + i) * pairs + pair]);
                const float w = wx[px * m.nx + i];
                h.x = fmaf(w, s.x, h.x), h.y = fmaf(w, s.y, h.y);
            }
            const float w = wy[py * m.ny + j];
            r.x = fmaf(w, h.x, r.x), r.y = fmaf(w, h.y, r.y);
        }
        return r;
    };
    const long long pixel = ((long long)b * m.H + y) * m.W + x;
    if constexpr (!Argmax) {
        const long long plane = (long long)m.H * m.W;
        float* o = reinterpret_cast<float*>(out) + b * plane * m.classes + (long long)y * m.W + x;
        if (inside)
            for (int c = 0; c < m.classes; c += 2) {
                const float2 s = sum(c / 2);
                o[c * plane] = s.x;
                if (c + 1 < m.classes) o[(c + 1) * plane] = s.y;
            }
    } else {
        const int words = (m.classes + 63) / 64;
        float low = -INFINITY, most = 0.f;  // the largest of the classes' smallest scores; the largest |score|, inf if one is not finite
        float hi[4][2];                      // this thread's pairs t, t + 256, ... (up to 2048 classes)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int pair = t + 256 * j;
            hi[j][0] = hi[j][1] = -INFINITY;
            if (2 * pair >= m.classes) continue;
            float2 lo = {INFINITY, INFINITY}, up = {-INFINITY, -INFINITY};
            for (int k = 0; k < S; ++k) {
                const float2 s = __half22float2(v[k * pairs + pair]);
                lo.x = fminf(lo.x, s.x), lo.y = fminf(lo.y, s.y), up.x = fmaxf(up.x, s.x), up.y = fmaxf(up.y, s.y);
                most = isfinite(s.x) && isfinite(s.y) ? fmaxf(most, fmaxf(fabsf(s.x), fabsf(s.y))) : INFINITY;
            }
            low = fmaxf(low, 2 * pair + 1 < m.classes ? fmaxf(lo.x, lo.y) : lo.x);
            hi[j][0] = up.x, hi[j][1] = up.y;
        }
#pragma unroll
        for (int d = 16; d; d >>= 1) low = fmaxf(low, __shfl_xor_sync(~0u, low, d)), most = fmaxf(most, __shfl_xor_sync(~0u, most, d));
        if (!lane) top[warp] = {low, most};
        __syncthreads();
#pragma unroll
        for (int w = 0; w < 8; ++w) low = fmaxf(low, top[w].x), most = fmaxf(most, top[w].y);
        const bool every = !(most < INFINITY);
        const float limit = low - 1e-5f * most;  // far above the rounding of the sums
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = 2 * (t + 256 * j);
            const unsigned even = __ballot_sync(~0u, c < m.classes && (every || hi[j][0] >= limit));
            const unsigned odd = __ballot_sync(~0u, c + 1 < m.classes && (every || hi[j][1] >= limit));
            if (!lane && 8 * j + warp < words) mask[2 * (8 * j + warp)] = even, mask[2 * (8 * j + warp) + 1] = odd;
        }
        __syncthreads();
        if (!inside) return;
        int left = 0, arg = 0;
        for (int w = 0; w < words; ++w) {
            const unsigned e = mask[2 * w], o = mask[2 * w + 1];
            left += __popc(e) + __popc(o);
            if (e | o) arg = 64 * w + 2 * (__ffs(e | o) - 1) + !(e & (e | o) & -(e | o));
        }
        if (left > 1) {
            float best = -INFINITY;
            arg = 0;
            for (int w = 0; w < words; ++w)
                for (unsigned e = mask[2 * w], o = mask[2 * w + 1], any = e | o; any; any &= any - 1) {
                    const int bit = __ffs(any) - 1, c = 64 * w + 2 * bit;
                    const float2 s = sum(c / 2);
                    if (e >> bit & 1 && better(s.x, best)) best = s.x, arg = c;
                    if (o >> bit & 1 && better(s.y, best)) best = s.y, arg = c + 1;
                }
        }
        reinterpret_cast<long long*>(out)[pixel] = arg;
    }
}

extern "C" __global__ void __launch_bounds__(256) labels(long long* out, Maps m) { upsample<true>(m, out); }
extern "C" __global__ void __launch_bounds__(256) logits(float* out, Maps m) { upsample<false>(m, out); }
