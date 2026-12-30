// `flash_hacc.cu` for AMD GPUs, on the matrix instructions of RDNA 3 (`../hip/attention.h`): the same kernels, but a block is one
// wave with 16, 32 or 64 queries (`_amd_rows` in __init__.py) that reads K and V straight from global memory.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "attention.h"

namespace {

// RP 1: a decomposed relative-position bias is added to the scores, h[i][j / kwid] + w[i][j % kwid]; rs: h's and w's
// (b, h, n) strides. RP 3: a dense bias h[i][j], rs its strides, rows of ceil(nk / 8) * 8 halves. RP 2: BEiT's bias table per
// head, h[head * rs[0] + entry], see flash_hacc.cu.
struct Rel {
    const __half *h, *w;
    const int64_t* rs;
    int kwid;
};

// The bias of one query for the 8 keys key + 2 e + upper().
template <int RP>
struct Bias {
    Global h, w;
    int kwid, from, last;
    DEVICE Bias(Rel const& r, int b, int head, int row, int nk) : kwid(r.kwid) {
        h = (Global)r.h, w = (Global)r.w, from = last = 0;
        if constexpr (RP == 1) w += b * r.rs[3] + head * r.rs[4] + row * r.rs[5];
        if constexpr (RP == 1 || RP == 3) h += b * r.rs[0] + head * r.rs[1] + row * r.rs[2];
        if constexpr (RP == 2) {
            const int span = 2 * kwid - 1, rows = (nk - 1) / kwid, cell = row - 1;
            h += head * r.rs[0];
            last = (2 * rows - 1) * span;
            from = cell < 0 ? -1 : (cell / kwid + rows - 1) * span + cell % kwid + kwid - 1;
        }
    }
    struct Held {
        Half16 terms;  // of the 16 keys from `key` on
        float down;
    };
    DEVICE Held fetch(int key, int nk) const {
        Held t;
        if constexpr (RP == 3) {
            const int end = (nk + 7) / 8 * 8;  // a row's halves
            t.terms = load(h + min(key, end - 8), key + 16 > end);
        } else if constexpr (RP == 1) {
            const int row = key / kwid;
            if (kwid % 16 == 0) {  // the 16 keys are of one row of the grid
                typedef _Float16 Terms __attribute__((vector_size(32), aligned(4)));
                t.terms = *(GLOBAL Terms*)(w + key - row * kwid);
                t.down = h[row];
            }
        }
        return t;
    }
    DEVICE void add(float (&s)[8], int key, int nk, Held const& t) const {
        if (RP == 3 || (RP == 1 && kwid % 16 == 0)) {
            const float down = RP == 1 ? t.down : 0.f;
#pragma unroll
            for (int e = 0; e < 8; ++e) s[e] += (down + in_upper((float)t.terms[2 * e + 1], (float)t.terms[2 * e])) * LOG2E;
            return;
        }
        const int row = key / kwid;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int j = min(key + 2 * e + (upper() ? 1 : 0), nk - 1);
            if constexpr (RP == 1) {
                const int c = j - row * kwid, more = kwid >= 16 ? (c >= kwid ? 1 : 0) : c / kwid;
                s[e] += ((float)h[row + more] + (float)w[c - more * kwid]) * LOG2E;
            } else {
                const int cell = j - 1, to = cell < 0 ? -1 : cell + cell / kwid * (kwid - 1);
                const int entry = from < 0 ? (to < 0 ? last + 2 : last) : to < 0 ? last + 1 : from - to;
                s[e] += (float)h[entry] * LOG2E;
            }
        }
    }
};

// st: (batch, head, row) strides of q, k, v and o
template <int RP>
struct Strided {
    static constexpr bool BIAS = RP != 0;
    Global q, k, v;
    __half* o;
    const int64_t* st;
    Rel rel;
    int nk;
    DEVICE Strided(const __half* q_, const __half* k_, const __half* v_, __half* o_, const int64_t* s, int n, Rel r)
        : st(s), rel(r), nk(n) {
        const int b = blockIdx.z, head = blockIdx.y;
        q = (Global)q_ + b * s[0] + head * s[1], k = (Global)k_ + b * s[3] + head * s[4];
        v = (Global)v_ + b * s[6] + head * s[7], o = o_ + b * s[9] + head * s[10];
    }
    DEVICE Global query(int i) const { return q + i * st[2]; }
    DEVICE Global key(int j) const { return k + j * st[5]; }
    DEVICE Global value(int j) const { return v + j * st[8]; }
    DEVICE __half* out(int i) const { return o + i * st[11]; }
    DEVICE Bias<RP> bias(int i) const { return Bias<RP>(rel, blockIdx.z, blockIdx.y, i, nk); }
};

template <int DH, int RP, int MM, int GROUP = 1>
DEVICE void flash(const __half* q, const __half* k, const __half* v, __half* o, const int64_t* st, int nq, int nk, float scale_log2,
                  int cv, Rel rel = Rel{nullptr, nullptr, nullptr, 1}) {
    const Strided<RP> rows(q, k, v, o, st, nk, rel);
    auto run = [&](int chunks) {
        attention<DH, MM, Strided<RP>, (MM * ((DH + 15) / 16) <= 8 ? 2 : 1), DH, GROUP>(
            rows, (blockIdx.x * GROUP + threadIdx.x / 32) * 16 * MM, nq, nk, scale_log2, chunks);
    };
    if (cv == DH / 8) run(DH / 8);  // code of its own, without the tests for columns that are not there
    else run(cv);
}

}  // namespace

#define KERNEL extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(32, 32))) void
#define ARGS                                                                                                          \
    const __half *q, const __half *k, const __half *v, __half *o, int64_t qb, int64_t qh, int64_t qn, int64_t kb,     \
        int64_t kh, int64_t kn, int64_t vb, int64_t vh, int64_t vn, int64_t ob, int64_t oh, int64_t on, int nq,       \
        int nk, float scale_log2, int cv
#define RUN(DH, RP, MM, ...)                                                                                          \
    const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};                                          \
    flash<DH, RP, MM>(q, k, v, o, st, nq, nk, scale_log2, cv, ##__VA_ARGS__)

// flash{d}s_{m}, flash{d}b_{m}: m tiles of 16 queries a wave
#define PLAIN(DH, MM)                                                                                                 \
    KERNEL flash##DH##s_##MM(ARGS) { RUN(DH, 0, MM); }                                                                \
    KERNEL flash##DH##b_##MM(ARGS, const __half* bias, int64_t bb, int64_t bh, int64_t bn) {                          \
        const int64_t rs[3] = {bb, bh, bn};                                                                           \
        RUN(DH, 3, MM, Rel{bias, nullptr, rs, 1});                                                                    \
    }
#define UP_TO_4(DH) PLAIN(DH, 1) PLAIN(DH, 2) PLAIN(DH, 4)
#define UP_TO_2(DH) PLAIN(DH, 1) PLAIN(DH, 2)
UP_TO_4(16) UP_TO_4(32) UP_TO_2(48) UP_TO_2(64) UP_TO_2(80) UP_TO_2(96) UP_TO_2(128) PLAIN(192, 1) PLAIN(256, 1)

// flash{d}s_{m}x{g}: blocks of g waves that share their keys and values
#define GROUPED(DH, MM, GROUP)                                                                                                \
    extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(32 * GROUP, 32 * GROUP))) void                   \
        flash##DH##s_##MM##x##GROUP(ARGS) {                                                                                    \
        const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};                                      \
        flash<DH, 0, MM, GROUP>(q, k, v, o, st, nq, nk, scale_log2, cv);                                               \
    }
GROUPED(32, 2, 4) GROUPED(48, 2, 4) GROUPED(64, 2, 4) GROUPED(64, 2, 8) GROUPED(80, 1, 4) GROUPED(96, 1, 4) GROUPED(128, 1, 4)

// flash{d}s_rp_{m}, flash{d}s_rp_{m}x{g}: the same with RP 1
#define RP_ARGS                                                                                                       \
    ARGS, const __half *relh, const __half *relw, int64_t hb, int64_t hh, int64_t hn, int64_t wb, int64_t wh, int64_t wn, int kwid
#define DECOMPOSED(DH, MM)                                                                                            \
    KERNEL flash##DH##s_rp_##MM(RP_ARGS) {                                                                            \
        const int64_t rs[6] = {hb, hh, hn, wb, wh, wn};                                                               \
        RUN(DH, 1, MM, Rel{relh, relw, rs, kwid});                                                                    \
    }
#define DECOMPOSED_GROUPED(DH, MM, GROUP)                                                                             \
    extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(32 * GROUP, 32 * GROUP))) void                   \
        flash##DH##s_rp_##MM##x##GROUP(RP_ARGS) {                                                                     \
        const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on}, rs[6] = {hb, hh, hn, wb, wh, wn};    \
        flash<DH, 1, MM, GROUP>(q, k, v, o, st, nq, nk, scale_log2, cv, Rel{relh, relw, rs, kwid});                   \
    }
DECOMPOSED(64, 2) DECOMPOSED(80, 1)
DECOMPOSED_GROUPED(64, 2, 4) DECOMPOSED_GROUPED(64, 2, 8) DECOMPOSED_GROUPED(80, 1, 4) DECOMPOSED_GROUPED(80, 1, 8)
KERNEL flash64s_table(ARGS, const __half* table, int64_t th, int kwid) { RUN(64, 2, 2, Rel{table, nullptr, &th, kwid}); }

// Packed variable-length sequences, see flash_hacc.cu
KERNEL varlen64s(const __half* q, const __half* k, const __half* v, __half* o, const int* cu, const int* kstart, const int* klen,
                 int64_t qh, int64_t qn, int64_t kh, int64_t kn, int64_t vh, int64_t vn, int64_t oh, int64_t on,
                 float scale_log2) {
    const int s = blockIdx.z, q0 = cu[s], nq = cu[s + 1] - q0, k0 = kstart[s], nk = klen[s];
    if (int(blockIdx.x) * 32 >= nq || nk <= 0) return;  // uniform over the block
    const int64_t st[12] = {0, qh, qn, 0, kh, kn, 0, vh, vn, 0, oh, on};
    flash<64, 0, 2>(q + q0 * qn, k + k0 * kn, v + k0 * vn, o + q0 * on, st, nq, nk, scale_log2, 8);
}
