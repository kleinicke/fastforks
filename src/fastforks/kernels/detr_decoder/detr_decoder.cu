// What an RT-DETR / D-FINE decoder does between its matrix products, one launch per step: layer norms with the sum before and
// after them, the deformable sampling, the box heads, the two top-k selections. fp32 math on fp16 rows, one rounding per output.
#include <cuda_fp16.h>
#include <stdint.h>

#define DEVICE __device__ __forceinline__

DEVICE float clamped(float x, float limit) { return x > limit ? limit : x < -limit ? -limit : x; }  // NaN stays NaN

// ---------------------------------------------------------------- layer_norm
struct Norm {
    const __half* x;         // [rows, stride]
    const __half* gate;      // [rows, 2 d] or null: x = gate[:d] * x[:d] + gate[d:] * x[d:2d]
    const uint8_t* valid;    // [tokens] or null: the rows (row % tokens) with 0 are `fill`
    const float *fill, *w, *b;  // [d]
    const __half* plus;      // [rows, d] or null
    __half* out;             // [rows, out_stride]: LN(x limited to the fp16 range)
    __half* sum;             // [rows, d] or null: out + (`plus` limited to +-limit)
    long long rows;
    int d, stride, out_stride, tokens;
    float eps, limit;
};

DEVICE void unpack(const uint4& u, float* v) {
    const __half2* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h[j]);
        v[2 * j] = f.x, v[2 * j + 1] = f.y;
    }
}
DEVICE uint4 pack(const float* v) {
    uint4 u;
#pragma unroll
    for (int j = 0; j < 4; ++j) reinterpret_cast<__half2*>(&u)[j] = __floats2half2_rn(v[2 * j], v[2 * j + 1]);
    return u;
}

// One warp per row, 8 values per thread: d a multiple of 8 up to 256.
extern "C" __global__ void __launch_bounds__(256) layer_norm(Norm n) {
    const long long row = (long long)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= n.rows) return;
    const int i = (threadIdx.x & 31) * 8;
    const bool on = i < n.d, filled = n.valid && !n.valid[row % n.tokens];
    float v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, mean = 0.f, var = 0.f, p[8];
    float4 w[2], b[2];
    uint4 plus;
    if (on) {
        const __half* x = n.x + row * n.stride + i;
        const uint4 u = *reinterpret_cast<const uint4*>(x);
        w[0] = *reinterpret_cast<const float4*>(n.w + i), w[1] = *reinterpret_cast<const float4*>(n.w + i + 4);
        b[0] = *reinterpret_cast<const float4*>(n.b + i), b[1] = *reinterpret_cast<const float4*>(n.b + i + 4);
        if (n.sum) plus = *reinterpret_cast<const uint4*>(n.plus + row * n.d + i);
        if (n.gate) {
            const __half* g = n.gate + row * 2 * n.d + i;
            const uint4 g0 = *reinterpret_cast<const uint4*>(g), g1 = *reinterpret_cast<const uint4*>(g + n.d),
                        u1 = *reinterpret_cast<const uint4*>(x + n.d);
            float a[8], c[8], e[8];
            unpack(u, v), unpack(g0, a), unpack(g1, c), unpack(u1, e);
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = a[j] * v[j] + c[j] * e[j];
        } else
            unpack(u, v);
        if (filled)
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = n.fill[i + j];
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = clamped(v[j], 65504.f), mean += v[j];
    }
#pragma unroll
    for (int s = 16; s; s >>= 1) mean += __shfl_xor_sync(~0u, mean, s);
    mean /= (float)n.d;
    if (on)
#pragma unroll
        for (int j = 0; j < 8; ++j) var += (v[j] - mean) * (v[j] - mean);
#pragma unroll
    for (int s = 16; s; s >>= 1) var += __shfl_xor_sync(~0u, var, s);
    if (!on) return;
    const float scale = rsqrtf(var / (float)n.d + n.eps);
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = (v[j] - mean) * scale * (&w[j / 4].x)[j % 4] + (&b[j / 4].x)[j % 4];
    const uint4 y = pack(v);
    *reinterpret_cast<uint4*>(n.out + row * n.out_stride + i) = y;
    if (!n.sum) return;
    unpack(y, v), unpack(plus, p);
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] += clamped(p[j], n.limit);
    *reinterpret_cast<uint4*>(n.sum + row * n.d + i) = pack(v);
}

// out = x + (y limited to +-limit)
extern "C" __global__ void __launch_bounds__(256) add_limited(const __half2* x, const __half2* y, __half2* out, float limit,
                                                              long long pairs) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    const float2 a = __half22float2(x[i]), b = __half22float2(y[i]);
    out[i] = __floats2half2_rn(a.x + clamped(b.x, limit), a.y + clamped(b.y, limit));
}

// ---------------------------------------------------------------- deform
struct Level {  // of a channels-last fp16 map: element (b, head, y, x, c) at p[b * sb + head * dh + y * sy + x * sx + c], aligned to 16 bytes
    const __half* p;
    long long sb, sy, sx;
    int h, w, n;
};
struct Levels {
    Level v[4];
};

// The deformable cross-attention: with row = b * queries + q, per head
//   w = softmax(logits) over the points of all levels, at = ref_xy + offset * scale[p] * ref_wh * 0.5
//   out = sum_p w_p grid_sample(map(p), at)   (bilinear, zeros outside, align_corners=False)
// y: [rows, stride]: the offsets [heads, points, 2], then the logits [heads, points]. A group of 8 channels of a head has four threads,
// each with every fourth point (at most 16): short chains of loads, on the whole GPU at once.
extern "C" __global__ void __launch_bounds__(256) deform(const __half* y, const float* ref, const float* scale, __half* out, int stride,
                                                         int out_stride, int queries, int heads, int dh, int points, int levels,
                                                         long long total, Levels lv) {
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x, t = at / 4;
    if (t >= total) return;  // whole groups: `total` is their number
    const int groups = dh / 8, c = int(t % groups) * 8, head = int(t / groups % heads), part = int(at % 4);
    const long long row = t / groups / heads, b = row / queries;
    const __half* o = y + row * stride + head * points * 2;
    const __half* lg = y + row * stride + heads * points * 2 + head * points;
    float g[16], most = -INFINITY, all = 0.f, acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int j = 0; j < 16; ++j) g[j] = j < points ? __half2float(lg[j]) : -INFINITY;
    const float4 box = *reinterpret_cast<const float4*>(ref + row * 4);
#pragma unroll
    for (int j = 0; j < 16; ++j) most = fmaxf(most, g[j]);
#pragma unroll
    for (int j = 0; j < 16; ++j) all += __expf(g[j] - most);
    for (int j = part; j < points; j += 4) {
        int l = 0;
        for (int end = lv.v[0].n; j >= end && l < levels - 1; end += lv.v[l].n) ++l;
        const Level L = lv.v[l];
        const __half* map = L.p + b * L.sb + head * dh + c;
        const float s = scale[j] * 0.5f;
        const float x = (box.x + __half2float(o[2 * j]) * s * box.z) * L.w - 0.5f;
        const float v = (box.y + __half2float(o[2 * j + 1]) * s * box.w) * L.h - 0.5f;
        const float xf = floorf(x), yf = floorf(v), ax = x - xf, ay = v - yf;
        const float w = __expf(__half2float(lg[j]) - most) / all;
        const bool x0 = xf >= 0.f && xf < L.w, x1 = xf >= -1.f && xf < L.w - 1, y0 = yf >= 0.f && yf < L.h, y1 = yf >= -1.f && yf < L.h - 1;
        const long long xa = (long long)fminf(fmaxf(xf, 0.f), L.w - 1.f) * L.sx, xb = (long long)fminf(fmaxf(xf + 1.f, 0.f), L.w - 1.f) * L.sx;
        const long long ya = (long long)fminf(fmaxf(yf, 0.f), L.h - 1.f) * L.sy, yb = (long long)fminf(fmaxf(yf + 1.f, 0.f), L.h - 1.f) * L.sy;
        const float f[4] = {y0 && x0 ? w * (1.f - ay) * (1.f - ax) : 0.f, y0 && x1 ? w * (1.f - ay) * ax : 0.f,
                            y1 && x0 ? w * ay * (1.f - ax) : 0.f, y1 && x1 ? w * ay * ax : 0.f};
        // without a branch (weight 0 outside), so that the four loads overlap
        const uint4 m[4] = {*(const uint4*)(map + ya + xa), *(const uint4*)(map + ya + xb), *(const uint4*)(map + yb + xa),
                            *(const uint4*)(map + yb + xb)};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float u[8];
            unpack(m[i], u);
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] = fmaf(f[i], u[e], acc[e]);
        }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e)
#pragma unroll
        for (int k = 2; k; k >>= 1) acc[e] += __shfl_xor_sync(~0u, acc[e], k);
    if (!part) *reinterpret_cast<uint4*>(out + row * out_stride + head * dh + c) = pack(acc);
}

// ---------------------------------------------------------------- boxes
#define BINS 33

struct Boxes {
    const __half* h;                                     // [rows, d]: the box head's last hidden layer ...
    const float *w, *b;                                  // [4, d], [4]: ... and output layer, or null: `base` is given
    const float* prior;                                  // [rows, 4]
    float* base;                                         // [rows, 4] or null: base = sigmoid(w h + b + prior)
    const __half* bins;                                  // [rows, bins_stride] or null: the edge distributions' logits, 4 x BINS
    float* logits;                                       // [rows, 4 * BINS]: their sum over the layers (started where `w` is given)
    const float* project;                                // [BINS]
    float* ref;                                          // [rows, 4]: the boxes (centre x / y, width, height)
    __half* hidden;                                      // [rows, wide] or null: act(pw ref + pb), pw [wide, 4]
    const float *pw, *pb;
    float* quality;                                      // [rows] or null: q2w act(q1w stats + q1b) + q2b, q1w [64, 20]
    const float *q1w, *q1b, *q2w, *q2b;
    int d, bins_stride, wide, is_logit, silu;            // `is_logit`: the prior is one already, else a box
    float reg_scale;
};

DEVICE float activation(float x, int silu) { return silu ? x / (1.f + __expf(-x)) : fmaxf(x, 0.f); }
DEVICE float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
DEVICE float inverse_sigmoid(float x) {
    x = fminf(fmaxf(x, 0.f), 1.f);
    return logf(fmaxf(x, 1e-5f) / fmaxf(1.f - x, 1e-5f));
}

// One block per row.
extern "C" __global__ void __launch_bounds__(128) boxes(Boxes p) {
    __shared__ float4 part[4], ref;
    __shared__ float stats[20], one[4];
    const int row = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (p.w) {
        float4 s = {0.f, 0.f, 0.f, 0.f};
        for (int i = t; i < p.d; i += 128) {
            const float h = __half2float(p.h[(long long)row * p.d + i]);
            s.x += h * p.w[i], s.y += h * p.w[p.d + i], s.z += h * p.w[2 * p.d + i], s.w += h * p.w[3 * p.d + i];
        }
#pragma unroll
        for (int k = 16; k; k >>= 1)
            s.x += __shfl_xor_sync(~0u, s.x, k), s.y += __shfl_xor_sync(~0u, s.y, k), s.z += __shfl_xor_sync(~0u, s.z, k),
                s.w += __shfl_xor_sync(~0u, s.w, k);
        if (!lane) part[warp] = s;
        __syncthreads();
        if (t < 4) {
            float a = p.b[t];
#pragma unroll
            for (int k = 0; k < 4; ++k) a += (&part[k].x)[t];
            const float at = p.prior[row * 4 + t];
            a = sigmoid(a + (p.is_logit ? at : inverse_sigmoid(at)));
            (&ref.x)[t] = a;
            if (p.base) p.base[row * 4 + t] = a;
        }
    } else if (t < 4) (&ref.x)[t] = p.base[row * 4 + t];
    __syncthreads();
    if (p.bins) {
        float dist = 0.f;
        {  // a warp per edge, the last bin with the first: the softmax's mean position, its four largest values
            float a[2] = {-INFINITY, -INFINITY}, most, all = 0.f;
            const int bins = lane ? 1 : 2;
            for (int k = 0; k < bins; ++k) {
                const long long at = warp * BINS + lane + 32 * k;
                float* sum = p.logits + (long long)row * 4 * BINS + at;
                a[k] = __half2float(p.bins[(long long)row * p.bins_stride + at]) + (p.w ? 0.f : *sum);
                *sum = a[k];
            }
            most = fmaxf(a[0], a[1]);
#pragma unroll
            for (int k = 16; k; k >>= 1) most = fmaxf(most, __shfl_xor_sync(~0u, most, k));
            for (int k = 0; k < 2; ++k) a[k] = expf(a[k] - most), all += a[k];
#pragma unroll
            for (int k = 16; k; k >>= 1) all += __shfl_xor_sync(~0u, all, k);
            for (int k = 0; k < bins; ++k) a[k] /= all, dist += a[k] * p.project[lane + 32 * k];
#pragma unroll
            for (int k = 16; k; k >>= 1) dist += __shfl_xor_sync(~0u, dist, k);
            if (!lane) one[warp] = dist;
            if (p.quality) {
                float mean = 0.f;
                for (int j = 0; j < 4; ++j) {
                    float top = fmaxf(a[0], a[1]);
#pragma unroll
                    for (int k = 16; k; k >>= 1) top = fmaxf(top, __shfl_xor_sync(~0u, top, k));
                    const unsigned holds = __ballot_sync(~0u, a[0] == top || a[1] == top);
                    if (lane == __ffs(holds) - 1) a[a[0] == top ? 0 : 1] = -1.f;
                    if (!lane) stats[5 * warp + j] = top;
                    mean += top;
                }
                if (!lane) stats[5 * warp + 4] = mean * 0.25f;
            }
        }
        __syncthreads();
        if (!t) {  // the distances left, top, right, bottom from the centre of the base box
            const float4 r = ref;
            const float w = r.z / p.reg_scale, h = r.w / p.reg_scale, half = 0.5f * p.reg_scale;
            const float x0 = r.x - (half + one[0]) * w, y0 = r.y - (half + one[1]) * h, x1 = r.x + (half + one[2]) * w,
                        y1 = r.y + (half + one[3]) * h;
            ref = {(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0};
        }
        __syncthreads();
        if (p.quality) {
            float s = 0.f;
            if (t < 64) {
                float a = p.q1b[t];
                for (int k = 0; k < 20; ++k) a += p.q1w[t * 20 + k] * stats[k];
                s = p.q2w[t] * activation(a, p.silu);
            }
#pragma unroll
            for (int k = 16; k; k >>= 1) s += __shfl_xor_sync(~0u, s, k);
            if (!lane) one[warp] = s;
            __syncthreads();
            if (!t) p.quality[row] = one[0] + one[1] + p.q2b[0];
        }
    }
    const float4 r = ref;
    if (!t) *reinterpret_cast<float4*>(p.ref + row * 4) = r;
    if (p.hidden)
        for (int i = t; i < p.wide; i += 128) {
            const float* w = p.pw + 4 * i;
            p.hidden[(long long)row * p.wide + i] = __float2half(activation(w[0] * r.x + w[1] * r.y + w[2] * r.z + w[3] * r.w + p.pb[i], p.silu));
        }
}

// ---------------------------------------------------------------- top-k
// The largest class score of every row.
extern "C" __global__ void __launch_bounds__(256) best(const __half* scores, __half* out, int classes, int stride, long long rows) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    float m = -INFINITY;
    for (int k = 0; k < classes; k += 8) {
        const uint4 u = *reinterpret_cast<const uint4*>(scores + i * stride + k);
        const __half* h = reinterpret_cast<const __half*>(&u);
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (k + j < classes) m = fmaxf(m, __half2float(h[j]));
    }
    out[i] = __float2half(m);
}

typedef unsigned long long Key;  // the value's order in the high word, the lower index first in the low one: no two are equal

DEVICE Key key_of(float v, int i) {
    const unsigned u = __float_as_uint(v + 0.f);  // -0 as 0
    return ((Key)(u >> 31 ? ~u : u | 0x80000000u) << 32) | ~(unsigned)i;
}
DEVICE int index_of(Key k) { return (int)~(unsigned)k; }
DEVICE float value_of(Key k) {
    const unsigned u = (unsigned)(k >> 32);
    return __uint_as_float(u >> 31 ? u & 0x7fffffffu : ~u);
}

#define THREADS 512
#define SLOTS THREADS  // the most candidates (and results): one per thread
#define BUCKETS 2048

// The first bucket from the top with which `above` + the counts reach k, and the count over it. count: [BUCKETS] in shared memory.
DEVICE void bound(const int* count, int* group, int* found, int above, int k) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, own = BUCKETS / THREADS;
    int sum = 0;
#pragma unroll
    for (int j = 0; j < own; ++j) sum += count[t * own + j];
    int here = sum;  // of this lane and those after it
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const int next = __shfl_down_sync(~0u, here, s);
        if (lane + s < 32) here += next;
    }
    if (!lane) group[warp] = here;
    __syncthreads();
    int over = above + here - sum;
    for (int w = warp + 1; w < THREADS / 32; ++w) over += group[w];
    if (over < k && over + sum >= k) {
        int j = own;
        while (over + count[t * own + j - 1] < k) over += count[t * own + --j];
        found[0] = t * own + j - 1, found[1] = over;
    }
    __syncthreads();
}

// The `k` largest of the values `words(j, v)` -> v[0..8] at the indices 8 j .. 8 j + 7 (`NONE`: none there), j < n, sorted, in `list`: a
// histogram gives a bound with k to SLOTS values at or above it; they are collected and sorted. It has equal steps of the value; where
// that leaves too many (many equal values, or infinite ones), steps of the key, again over the bucket of the bound.
#define NONE 0xffffffffu
template <typename Words>
DEVICE void largest(int n, int k, Key* list, const Words& words) {
    __shared__ int count[BUCKETS], group[THREADS / 32], filled, found[2];
    __shared__ float range[THREADS / 32][2];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const auto each = [&](const auto& use) {
        for (int j = t; j < n; j += THREADS) {
            float v[8];
            words(j, v);
#pragma unroll
            for (int e = 0; e < 8; ++e)
                if (__float_as_uint(v[e]) != NONE) use(v[e], 8 * j + e);
        }
    };
    const auto clear = [&] {
#pragma unroll
        for (int j = 0; j < BUCKETS / THREADS; ++j) count[t + j * THREADS] = 0;
        __syncthreads();
    };
    float low = INFINITY, high = -INFINITY;
    each([&](float v, int) { low = fminf(low, v), high = fmaxf(high, v); });
    if (k <= THREADS && n >= THREADS) low = high;  // as many values as threads reach the smallest of their maxima
#pragma unroll
    for (int s = 16; s; s >>= 1) low = fminf(low, __shfl_xor_sync(~0u, low, s)), high = fmaxf(high, __shfl_xor_sync(~0u, high, s));
    if (!lane) range[warp][0] = low, range[warp][1] = high;
    if (!t) filled = 0;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < THREADS / 32; ++w) low = fminf(low, range[w][0]), high = fmaxf(high, range[w][1]);
    const float steps = (BUCKETS - 1) / (high - low);
    Key lo = 0, hi = ~(Key)0;
    int least = 0;
    bool done = 8 * n <= SLOTS;
    if (!done && steps > 0.f && steps < INFINITY) {
        clear();
        each([&](float v, int) {
            if (v >= low) atomicAdd(&count[(int)((v - low) * steps)], 1);
        });
        __syncthreads();
        bound(count, group, found, 0, k);
        done = found[1] + count[found[0]] <= SLOTS;
        if (done) least = found[0];
        __syncthreads();
    }
    if (done) {
        each([&](float v, int i) {
            if (8 * n <= SLOTS || (v >= low && (int)((v - low) * steps) >= least)) list[atomicAdd(&filled, 1)] = key_of(v, i);
        });
    } else {
        for (int above = 0; !done;) {
            const int shift = max(0, 64 - __clzll(hi - lo) - 11);
            clear();
            each([&](float v, int i) {
                const Key key = key_of(v, i);
                if (key >= lo && key <= hi) atomicAdd(&count[(key - lo) >> shift], 1);
            });
            __syncthreads();
            bound(count, group, found, above, k);
            above = found[1];
            done = above + count[found[0]] <= SLOTS;
            hi = min(hi, lo + ((Key)(found[0] + 1) << shift) - 1), lo += (Key)found[0] << shift;
            __syncthreads();
        }
        each([&](float v, int i) {
            const Key key = key_of(v, i);
            if (key >= lo) list[atomicAdd(&filled, 1)] = key;
        });
    }
    __syncthreads();
    Key own = t < filled ? list[t] : 0;  // bitonic, the largest first: partners in the warp by shuffles, others through `list`
    __syncthreads();
    for (int wide = 2; wide <= THREADS; wide *= 2)
        for (int step = wide / 2; step; step /= 2) {
            const int other = t ^ (step == wide / 2 ? wide - 1 : step);
            Key key;
            if (other >> 5 == warp) {
                key = __shfl_sync(~0u, own, other & 31);
            } else {
                list[t] = own;
                __syncthreads();
                key = list[other];
                __syncthreads();
            }
            own = (t < other) == (own > key) ? own : key;
        }
    list[t] = own;
    __syncthreads();
}

// Per image the `k` rows of `rows` [B, n, d] with the largest scores [B, n], and their `anchors` [n, 4]. One block per image.
extern "C" __global__ void __launch_bounds__(THREADS) pick_rows(const __half* scores, const uint4* rows, const float4* anchors, uint4* out,
                                                                float4* prior, int n, int k, int d) {
    __shared__ Key list[SLOTS];
    const __half* s = scores + (long long)blockIdx.x * n;
    largest((n + 7) / 8, k, list, [&](int j, float* v) {
        if (8 * j + 8 <= n && !(blockIdx.x * (n % 8) % 8)) {
            unpack(*reinterpret_cast<const uint4*>(s + 8 * j), v);
            return;
        }
        for (int e = 0; e < 8; ++e) v[e] = 8 * j + e < n ? __half2float(s[8 * j + e]) : __uint_as_float(NONE);
    });
    const int words = d / 8;
    for (int i = threadIdx.x; i < k * words; i += 4 * THREADS) {  // four loads at a time
        uint4 u[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int at = i + j * THREADS, r = at / words;
            if (at < k * words) u[j] = rows[((long long)blockIdx.x * n + index_of(list[r])) * words + at % words];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (i + j * THREADS < k * words) out[(long long)blockIdx.x * k * words + i + j * THREADS] = u[j];
    }
    for (int r = threadIdx.x; r < k; r += THREADS) prior[blockIdx.x * k + r] = anchors[index_of(list[r])];
}

// Per image the `k` best (query, class) pairs of the logits [B * queries, stride] (+ `quality` [B * queries]): their sigmoids, classes and
// boxes, centre x / y, width, height -> x0, y0, x1, y1.
extern "C" __global__ void __launch_bounds__(THREADS) pick_boxes(const __half* logits, const float* quality, const float4* boxes, float* scores,
                                                                 long long* labels, float4* out, int queries, int classes, int stride, int k) {
    __shared__ Key list[SLOTS];
    const long long first = (long long)blockIdx.x * queries;
    largest(queries * (stride / 8), k, list, [&](int j, float* v) {
        const long long q = first + j / (stride / 8);
        const int c = j % (stride / 8) * 8;
        const uint4 u = *reinterpret_cast<const uint4*>(logits + q * stride + c);
        const float add = quality ? quality[q] : 0.f;
        unpack(u, v);
#pragma unroll
        for (int e = 0; e < 8; ++e) v[e] = c + e < classes ? v[e] + add : __uint_as_float(NONE);
    });
    for (int r = threadIdx.x; r < k; r += THREADS) {
        const long long to = (long long)blockIdx.x * k + r;
        const int i = index_of(list[r]);
        const float4 b = boxes[first + i / stride];
        scores[to] = sigmoid(value_of(list[r]));
        labels[to] = i % stride;
        out[to] = {b.x - b.z / 2, b.y - b.w / 2, b.x + b.z / 2, b.y + b.w / 2};
    }
}
