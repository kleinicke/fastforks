// `interaction.cu` for AMD GPUs: the window attentions with 16-byte loads on the matrix instructions of RDNA 3
// (`../hip/attention.h`), the other kernels as they are. A wave has 32 of a window's queries; only the bias table goes to shared
// memory, so that the overlapping windows fit as well.
#define win_heads16v nvidia_win_heads16v
#define win_heads32v nvidia_win_heads32v
#define overlap_heads32v nvidia_overlap_heads32v
#include "interaction.cu"
#undef win_heads16v
#undef win_heads32v
#undef overlap_heads32v
#include "attention.h"

namespace amd {

constexpr int MM = 2;
__device__ __align__(16) const unsigned short nothing[32] = {};  // a row outside of the image

template <bool OVER>
struct Window {  // window (r, c) of hs x ws queries and kh x kw keys, see win_attn
    static constexpr bool BIAS = true;
    Global base;
    half* out_;
    const float* table;  // shared memory
    int64_t st, sy, sx, oy, ox;
    int r, c, hs, ws, kh, kw, hp, wp, sh, sw, row0, hk, first;
    bool last_row, last_col;

    DEVICE int row(int t) const { return OVER ? r * hs + t / ws : buffer_row(r * hs + t / ws, sh, hp, row0); }
    DEVICE int column(int t) const { return OVER ? c * ws + t % ws : (c * ws + t % ws + sw) % wp; }
    DEVICE Global query(int t) const { return base + row(t) * sy + column(t) * sx; }
    DEVICE half* out(int t) const { return out_ + row(t) * oy + column(t) * ox; }
    DEVICE Global key(int t) const {
        if (!OVER) return query(t) + st;
        const int y = r * hs + t / kw - (kh - hs) / 2, x = c * ws + t % kw - (kw - ws) / 2;
        const bool in = y >= -first && y < hk - first && x >= 0 && x < wp;
        return in ? base + y * sy + x * sx + st : (Global)(const half*)nothing;
    }
    DEVICE Global value(int t) const {
        const Global k = key(t);
        return OVER && k == (Global)(const half*)nothing ? k : k + st;
    }
    struct Bias {
        Window const& w;
        int from, zone;
        DEVICE void add(float (&s)[8], int key, int) const {
#pragma unroll
            for (int half8 = 0; half8 < 2; ++half8) {  // 8 keys share a row
                const int k = key + half8 * 8, ki = k / w.kw, kj = k % w.kw + (upper() ? 1 : 0);
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    float& v = s[half8 * 4 + e];
                    v += ((SHARED const float*)w.table)[from - ki * (w.ws + w.kw - 1) - kj - 2 * e];
                    if (!OVER && w.zone(ki, kj + 2 * e) != zone) v -= 100.f * LOG2E;
                }
            }
        }
    };
    DEVICE int zone(int y, int x) const { return (last_row && y >= hs - sh ? 2 : 0) + (last_col && x >= ws - sw ? 1 : 0); }
    DEVICE Bias bias(int t) const {
        const int y = t / ws, x = t % ws;
        return Bias{*this, (y + kh - 1) * (ws + kw - 1) + x + kw - 1, zone(y, x)};
    }
};

template <int D, bool OVER>
DEVICE void run(const half* qkv, half* out, const float* table, int64_t st, int64_t sb, int64_t sy, int64_t sx, int64_t ob, int64_t oy,
                int64_t ox, int d, int hs, int ws, int hp, int wp, int gh, int gw, int sh, int sw, float scale, int heads, int r0,
                int ghb, int row0, int kh, int kw, int hk, int first) {
    extern __shared__ __align__(16) unsigned char smem[];
    float* tab = reinterpret_cast<float*>(smem);
    const int head = blockIdx.x % heads, win = blockIdx.x / heads, tn = (hs + kh - 1) * (ws + kw - 1);
    const int c = win % gw, r = r0 + win / gw % ghb, b = win / (gw * ghb);
    for (int i = threadIdx.x; i < tn; i += blockDim.x) tab[i] = table[head * tn + i] * LOG2E;
    __syncthreads();
    const Window<OVER> rows{(Global)qkv + b * sb + first * sy + head * d, out + b * ob + head * d, tab, st, sy, sx, oy, ox, r, c, hs, ws, kh, kw,
                            hp, wp, sh, sw, row0, hk, first, r == gh - 1 && sh > 0, c == gw - 1 && sw > 0};
    attention<D, MM>(rows, (threadIdx.x >> 5) * 16 * MM, hs * ws, kh * kw, scale * LOG2E, d / 8);
}

}  // namespace amd

#define WIN_ATTN_AMD(NAME, D)                                                                                                \
    extern "C" __global__ void __launch_bounds__(256) NAME(const half* qkv, half* out, const float* table, int64_t st,       \
            int64_t sb, int64_t sy, int64_t sx, int64_t ob, int64_t oy, int64_t ox, int d, int hs, int ws, int hp, int wp,   \
            int gh, int gw, int sh, int sw, float scale, int heads, int r0, int ghb, int row0) {                             \
        amd::run<D, false>(qkv, out, table, st, sb, sy, sx, ob, oy, ox, d, hs, ws, hp, wp, gh, gw, sh, sw, scale, heads, r0, \
                           ghb, row0, hs, ws, 0, 0);                                                                         \
    }
WIN_ATTN_AMD(win_heads16v, 16)
WIN_ATTN_AMD(win_heads32v, 32)
extern "C" __global__ void __launch_bounds__(256) overlap_heads32v(const half* qkv, half* out, const float* table, int64_t st, int64_t sb,
        int64_t sy, int64_t sx, int64_t ob, int64_t oy, int64_t ox, int d, int ws, int ow, int h, int wp, int hk, int first,
        float scale, int heads) {
    amd::run<32, true>(qkv, out, table, st, sb, sy, sx, ob, oy, ox, d, ws, ws, h, wp, h / ws, wp / ws, 0, 0, scale, heads, 0, h / ws, 0,
                       ow, ow, hk, first);
}
