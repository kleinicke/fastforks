// `flash_hacc.cu` for AMD GPUs, on the matrix instructions of RDNA 3 (`../hip/wmma.h`): the same kernels, but a block is one wave
// with `ROWS` queries (`BLOCK_AMD` in __init__.py) that reads K and V straight from global memory, without shared memory. All
// sums are fp32, as fast as fp16 here.
//
// A lane has one query. S^T = K Q^T gives it that query's scores, the softmax follows in place, and O^T = V^T P^T takes its
// probabilities and one column of V. V is stored by rows: a product with the identity transposes a tile of it, for all of the
// wave's queries.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "wmma.h"

namespace {

constexpr float LOG2E = 1.4426950408889634f;
DEVICE float ex2(float v) { return __builtin_amdgcn_exp2f(v); }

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
    DEVICE void add(float (&s)[8], int key, int nk) const {
        if constexpr (RP == 3) {
            const int end = (nk + 7) / 8 * 8;  // a row's halves
            const Half16 v = load(h + min(key, end - 8), key + 16 > end);
#pragma unroll
            for (int e = 0; e < 8; ++e) s[e] += (float)(upper() ? v[2 * e + 1] : v[2 * e]) * LOG2E;
        } else if constexpr (RP != 0) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int j = min(key + 2 * e + (upper() ? 1 : 0), nk - 1);
                if constexpr (RP == 1) {
                    const int row = j / kwid;
                    s[e] += ((float)h[row] + (float)w[j - row * kwid]) * LOG2E;
                } else {
                    const int cell = j - 1, to = cell < 0 ? -1 : cell + cell / kwid * (kwid - 1);
                    const int entry = from < 0 ? (to < 0 ? last + 2 : last) : to < 0 ? last + 1 : from - to;
                    s[e] += (float)h[entry] * LOG2E;
                }
            }
        }
    }
};

constexpr int rows_of(int d) { return d <= 32 ? 64 : d <= 64 ? 32 : 16; }

// st: (batch, head, row) strides of q, k, v and o; cv: the 8-column chunks a row has, at most DH / 8
template <int DH, int RP>
DEVICE void flash(const __half* q_, const __half* k_, const __half* v_, __half* o, const int64_t* st, int nq, int nk,
                  float scale_log2, int cv, Rel rel = Rel{nullptr, nullptr, nullptr, 1}) {
    constexpr int MM = rows_of(DH) / 16, DT = (DH + 15) / 16, KT = DH <= 128 ? 2 : 1;  // tiles of queries, columns, keys
    constexpr bool KEEP = DH <= 128;                                                  // Q in registers
    const int lane = threadIdx.x & 15, b = blockIdx.z, head = blockIdx.y, q0 = blockIdx.x * 16 * MM;
    const Global q = (Global)q_ + b * st[0] + head * st[1], k = (Global)k_ + b * st[3] + head * st[4];
    const Global v = (Global)v_ + b * st[6] + head * st[7];
    o += b * st[9] + head * st[10];
    auto columns = [&](Global row, int c) {  // tile c of the columns; zeros after the last
        if (2 * c >= cv) return Half16{};
        return load(row + 16 * c, 2 * c + 1 == cv);
    };
    auto query = [&](int m, int c) { return columns(q + min(q0 + m * 16 + lane, nq - 1) * st[2], c); };

    Half16 kept[MM][DT];
    Float8 out[MM][DT];
    float peak[MM], total[MM];
#pragma unroll
    for (int m = 0; m < MM; ++m) {
        peak[m] = -INFINITY, total[m] = 0.f;
#pragma unroll
        for (int c = 0; c < DT; ++c) {
            out[m][c] = Float8{};
            if (KEEP) kept[m][c] = query(m, c);
        }
    }
    for (int key = 0; key < nk; key += 16 * KT) {
        Float8 score[MM][KT];
#pragma unroll
        for (int m = 0; m < MM; ++m)
#pragma unroll
            for (int j = 0; j < KT; ++j) score[m][j] = Float8{};
        Global kr[KT], vr[KT];
#pragma unroll
        for (int j = 0; j < KT; ++j) {
            const int64_t row = min(key + j * 16 + lane, nk - 1);
            kr[j] = k + row * st[5], vr[j] = v + row * st[8];
        }
#pragma unroll
        for (int c = 0; c < DT; ++c) {
            Half16 kt[KT];
#pragma unroll
            for (int j = 0; j < KT; ++j) kt[j] = columns(kr[j], c);
#pragma unroll
            for (int m = 0; m < MM; ++m) {
                const Half16 qt = KEEP ? kept[m][c] : query(m, c);
#pragma unroll
                for (int j = 0; j < KT; ++j) score[m][j] = multiply(kt[j], qt, score[m][j]);
            }
        }
        Half16 p[MM][KT];
#pragma unroll
        for (int m = 0; m < MM; ++m) {
            float s[KT][8], top = peak[m];
            const Bias<RP> bias(rel, b, head, min(q0 + m * 16 + lane, nq - 1), nk);
#pragma unroll
            for (int j = 0; j < KT; ++j) {
                const int first = key + j * 16;
#pragma unroll
                for (int e = 0; e < 8; ++e) s[j][e] = score[m][j][e] * scale_log2;
                if (first < nk) bias.add(s[j], first, nk);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (first + 2 * e + (upper() ? 1 : 0) >= nk) s[j][e] = -INFINITY;
                    top = fmaxf(top, s[j][e]);
                }
            }
            top = fmaxf(top, opposite(top));
            const float alpha = ex2(peak[m] - top);
            peak[m] = top, total[m] *= alpha;
#pragma unroll
            for (int c = 0; c < DT; ++c) out[m][c] *= alpha;
#pragma unroll
            for (int j = 0; j < KT; ++j) {
                Half8 own;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float one = ex2(s[j][e] - top);
                    total[m] += one;
                    own[e] = (_Float16)one;
                }
                p[m][j] = all(own);
            }
        }
#pragma unroll
        for (int c = 0; c < DT; ++c)
#pragma unroll
            for (int j = 0; j < KT; ++j) {
                const Half16 vt = transpose(columns(vr[j], c));
#pragma unroll
                for (int m = 0; m < MM; ++m) out[m][c] = multiply(vt, p[m][j], out[m][c]);
            }
    }
#pragma unroll
    for (int m = 0; m < MM; ++m) {
        const int row = q0 + m * 16 + lane;
        const float inv = 1.f / (total[m] + opposite(total[m]));
#pragma unroll
        for (int c = 0; c < DT; ++c) {
            float x[8];
            eight(out[m][c], x);
            const int chunk = 2 * c + (upper() ? 1 : 0);
            Half8 h;
#pragma unroll
            for (int e = 0; e < 8; ++e) h[e] = (_Float16)(x[e] * inv);
            if (row < nq && chunk < cv) *(Aligned8*)(o + row * st[11] + chunk * 8) = h;
        }
    }
}

}  // namespace

#define KERNEL extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(32, 32))) void
#define ARGS                                                                                                          \
    const __half *q, const __half *k, const __half *v, __half *o, int64_t qb, int64_t qh, int64_t qn, int64_t kb,     \
        int64_t kh, int64_t kn, int64_t vb, int64_t vh, int64_t vn, int64_t ob, int64_t oh, int64_t on, int nq,       \
        int nk, float scale_log2, int cv
#define RUN(DH, RP, ...)                                                                                              \
    const int64_t st[12] = {qb, qh, qn, kb, kh, kn, vb, vh, vn, ob, oh, on};                                          \
    flash<DH, RP>(q, k, v, o, st, nq, nk, scale_log2, cv, ##__VA_ARGS__)

#define PLAIN(DH)                                                                                                     \
    KERNEL flash##DH##s(ARGS) { RUN(DH, 0); }                                                                         \
    KERNEL flash##DH##b(ARGS, const __half* bias, int64_t bb, int64_t bh, int64_t bn) {                               \
        const int64_t rs[3] = {bb, bh, bn};                                                                           \
        RUN(DH, 3, Rel{bias, nullptr, rs, 1});                                                                        \
    }
PLAIN(8) PLAIN(32) PLAIN(40) PLAIN(48) PLAIN(56) PLAIN(64) PLAIN(72) PLAIN(80) PLAIN(96) PLAIN(128) PLAIN(192)
PLAIN(256)

#define RELATIVE(NAME)                                                                                                \
    KERNEL NAME(ARGS, const __half* relh, const __half* relw, int64_t hb, int64_t hh, int64_t hn, int64_t wb,         \
                int64_t wh, int64_t wn, int kwid) {                                                                   \
        const int64_t rs[6] = {hb, hh, hn, wb, wh, wn};                                                               \
        RUN(64, 1, Rel{relh, relw, rs, kwid});                                                                        \
    }
RELATIVE(flash64s_rp)
// The variants for NVIDIA GPUs, never launched here: a library has all of its functions
KERNEL flash64(ARGS) { RUN(64, 0); }
KERNEL flash64w(ARGS) { RUN(64, 0); }
KERNEL flash64ws(ARGS) { RUN(64, 0); }
RELATIVE(flash64_rp)
KERNEL flash64s_table(ARGS, const __half* table, int64_t th, int kwid) { RUN(64, 2, Rel{table, nullptr, &th, kwid}); }

// Packed variable-length sequences, see flash_hacc.cu
KERNEL varlen64s(const __half* q, const __half* k, const __half* v, __half* o, const int* cu, const int* kstart, const int* klen,
                 int64_t qh, int64_t qn, int64_t kh, int64_t kn, int64_t vh, int64_t vn, int64_t oh, int64_t on,
                 float scale_log2) {
    const int s = blockIdx.z, q0 = cu[s], nq = cu[s + 1] - q0, k0 = kstart[s], nk = klen[s];
    if (int(blockIdx.x) * rows_of(64) >= nq || nk <= 0) return;  // uniform over the block
    const int64_t st[12] = {0, qh, qn, 0, kh, kn, 0, vh, vn, 0, oh, on};
    flash<64, 0>(q + q0 * qn, k + k0 * kn, v + k0 * vn, o + q0 * on, st, nq, nk, scale_log2, 8);
}
