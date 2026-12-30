// Attention on the matrix instructions of RDNA 3 (`wmma.h`), straight from global memory, for the libraries that bring rows of
// their own.
#pragma once
#include "wmma.h"

constexpr float LOG2E = 1.4426950408889634f;
DEVICE float ex2(float v) { return __builtin_amdgcn_exp2f(v); }
typedef _Float16 Pair __attribute__((ext_vector_type(2)));
DEVICE float add_all(Half8 v, float sum) {
    const Pair one = {1, 1};
#pragma unroll
    for (int i = 0; i < 4; ++i) sum = __builtin_amdgcn_fdot2(Pair{v[2 * i], v[2 * i + 1]}, one, sum, false);
    return sum;
}

// What a bias loads for 16 keys, asked for before the products of their scores: it arrives during them. Only for a type with `fetch`.
struct Nothing {};
template <class B>
DEVICE auto fetch(B const& bias, int key, int nk, int) -> decltype(bias.fetch(key, nk)) { return bias.fetch(key, nk); }
template <class B>
DEVICE Nothing fetch(B const&, int, int, long) { return {}; }
template <class B, class T>
DEVICE void add_bias(B const& bias, float (&s)[8], int key, int nk, T const& held) { bias.add(s, key, nk, held); }
template <class B>
DEVICE void add_bias(B const& bias, float (&s)[8], int key, int nk, Nothing const&) { bias.add(s, key, nk); }

template <int N>
DEVICE SHARED Aligned16* shared_tiles() {  // N tiles of 16 x 16 halfs in the block's shared memory
    __shared__ __align__(16) __half tiles[N * 256];
    return (SHARED Aligned16*)(SHARED char*)tiles;
}

// Attention of MM x 16 queries from `q0` on by one wave, with DH columns (`cv` chunks of 8 that a row has, at most DH / 8). `rows`
// has the addresses: query(i), key(j), value(j), out(i) (null: not written), and what is added to a query's scores:
// bias(i).add(scores, key, nk) for the 8 keys key + 2 e + upper(), if BIAS. All sums are fp32, as fast as fp16 here.
//
// A lane has one query. S^T = K Q^T gives it that query's scores, the softmax follows in place, and O^T = V^T P^T takes its
// probabilities and one column of V (as wide as K, or DV columns). V is stored by rows: a product with the identity transposes a tile of it, for all of the
// wave's queries.
//
// GROUP: the block's waves, each with queries of its own. Each loads 16 of GROUP x 16 keys and values (transposed) to shared memory,
// for all of them: with thousands of keys, waves that read all of them by themselves wait for the memory.
template <int DH, int MM, class Rows, int KT = (MM * ((DH + 15) / 16) <= 8 ? 2 : 1), int DV = DH, int GROUP = 1>  // KT: tiles of keys at a time
DEVICE void attention(Rows const& rows, int q0, int nq, int nk, float scale_log2, int cv = DH / 8) {
    const int vv = DV == DH ? cv : DV / 8;
    constexpr int DT = (DH + 15) / 16, VT = (DV + 15) / 16;  // tiles of columns
    constexpr bool KEEP = MM * DT <= 8;  // Q in registers
    const int lane = threadIdx.x & 15;
    auto columns = [&](Global row, int c, int chunks) {  // tile c of the columns; zeros after the last
        if (2 * c >= chunks) return Half16{};
        return load(row + 16 * c, 2 * c + 1 == chunks);
    };
    auto query = [&](int m, int c) { return columns(rows.query(min(q0 + m * 16 + lane, nq - 1)), c, cv); };

    Half16 kept[MM][DT];
    Float8 out[MM][VT];
    float peak[MM], total[MM];
#pragma unroll
    for (int m = 0; m < MM; ++m) {
        peak[m] = -3.402823466e38f, total[m] = 0.f;  // finite: a query whose keys are all masked has no NaN
#pragma unroll
        for (int c = 0; c < VT; ++c) out[m][c] = Float8{};
#pragma unroll
        for (int c = 0; c < DT; ++c)
            if (KEEP) kept[m][c] = query(m, c);
    }
    SHARED Aligned16 *stage = nullptr, *stage_v = nullptr;
    if constexpr (GROUP > 1) stage = shared_tiles<GROUP * (DT + VT)>(), stage_v = stage + GROUP * DT * 16;
    for (int key = 0; key < nk; key += 16 * KT) {
        const int slot = key / 16 % GROUP;
        if (GROUP > 1 && slot == 0) {
            const int wave = threadIdx.x / 32, row = min(key + wave * 16 + lane, nk - 1);
            Half16 kt[DT], vt[VT];
#pragma unroll
            for (int c = 0; c < DT; ++c) kt[c] = columns(rows.key(row), c, cv);
#pragma unroll
            for (int c = 0; c < VT; ++c) vt[c] = transpose_even_odd(columns(rows.value(row), c, vv));
            sync_shared();
            if (!upper()) {
#pragma unroll
                for (int c = 0; c < DT; ++c) stage[(wave * DT + c) * 16 + lane] = kt[c];
#pragma unroll
                for (int c = 0; c < VT; ++c) stage_v[(wave * VT + c) * 16 + lane] = vt[c];
            }
            sync_shared();
        }
        Float8 score[MM][KT];
#pragma unroll
        for (int m = 0; m < MM; ++m)
#pragma unroll
            for (int j = 0; j < KT; ++j) score[m][j] = Float8{};
        decltype(fetch(rows.bias(0), 0, nk, 0)) held[MM][KT];
        if (Rows::BIAS)
#pragma unroll
            for (int m = 0; m < MM; ++m) {
                const auto bias = rows.bias(min(q0 + m * 16 + lane, nq - 1));
#pragma unroll
                for (int j = 0; j < KT; ++j)
                    if (key + j * 16 < nk) held[m][j] = fetch(bias, key + j * 16, nk, 0);
            }
        Global kr[KT], vr[KT];
#pragma unroll
        for (int j = 0; j < KT; ++j) {
            const int row = min(key + j * 16 + lane, nk - 1);
            kr[j] = rows.key(row), vr[j] = rows.value(row);
        }
#pragma unroll
        for (int c = 0; c < DT; ++c) {
            Half16 kt[KT];
#pragma unroll
            for (int j = 0; j < KT; ++j) kt[j] = GROUP > 1 ? Half16(stage[((slot + j) * DT + c) * 16 + lane]) : columns(kr[j], c, cv);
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
            float s[KT][8], most = -INFINITY;
            const float unit = Rows::BIAS ? 1.f : scale_log2;  // without a bias the scores are scaled on their way into the exponential
            const auto bias = rows.bias(min(q0 + m * 16 + lane, nq - 1));
#pragma unroll
            for (int j = 0; j < KT; ++j) {
                const int first = key + j * 16;
#pragma unroll
                for (int e = 0; e < 8; ++e) s[j][e] = Rows::BIAS ? score[m][j][e] * scale_log2 : score[m][j][e];
                if (Rows::BIAS && first < nk) add_bias(bias, s[j], first, nk, held[m][j]);
                if (first + 16 > nk)
#pragma unroll
                    for (int e = 0; e < 8; ++e)
                        if (first + 2 * e + (upper() ? 1 : 0) >= nk) s[j][e] = -INFINITY;
#pragma unroll
                for (int e = 0; e < 8; ++e) most = fmaxf(most, s[j][e]);
            }
            // The exponentials are relative to the highest score so far. After the first keys most tiles have no higher one for any
            // query of the wave: the sums keep their scale. A reference with some room above it would save more of these steps,
            // but rounds the largest weights, which are 1 here.
            most = fmaxf(most, opposite(most)) * unit;
            if (__builtin_amdgcn_ballot_w32(most > peak[m])) {
                const float top = fmaxf(peak[m], most), alpha = ex2(peak[m] - top);
                peak[m] = top, total[m] *= alpha;
#pragma unroll
                for (int c = 0; c < VT; ++c) out[m][c] *= alpha;
            }
#pragma unroll
            for (int j = 0; j < KT; ++j) {
                Half8 own;
#pragma unroll
                for (int e = 0; e < 8; ++e) own[e] = (_Float16)ex2(fmaf(s[j][e], unit, -peak[m]));
                total[m] = add_all(own, total[m]);
                p[m][j] = even_odd(own);
            }
        }
#pragma unroll
        for (int c = 0; c < VT; ++c)
#pragma unroll
            for (int j = 0; j < KT; ++j) {
                const Half16 vt = GROUP > 1 ? Half16(stage_v[((slot + j) * VT + c) * 16 + lane]) : transpose_even_odd(columns(vr[j], c, vv));
#pragma unroll
                for (int m = 0; m < MM; ++m) out[m][c] = multiply(vt, p[m][j], out[m][c]);
            }
    }
    // One tile of 8 columns at a time, as a loop that shifts the sums down: every launch loads its code again (`fused_conv.h`)
    float inv = 0.f;
#pragma clang loop unroll(disable)
    for (int m = 0, c = 0, piece = 0; piece < MM * VT; ++piece) {
        if (c == 0) {
            const float sum = total[0] + opposite(total[0]);
            inv = sum == 0.f ? 0.f : 1.f / sum;  // no keys: zeros, as PyTorch
#pragma unroll
            for (int i = 1; i < MM; ++i) total[i - 1] = total[i];
        }
        float x[8];
        eight(out[0][0], x);
        const int row = q0 + m * 16 + lane, chunk = 2 * c + (upper() ? 1 : 0);
        if (row < nq && chunk < vv) {
            Half8 h;
#pragma unroll
            for (int e = 0; e < 8; ++e) h[e] = (_Float16)(x[e] * inv);
            if (__half* to = rows.out(row)) *(Aligned8*)(to + chunk * 8) = h;
        }
#pragma unroll
        for (int i = 1; i < MM * VT; ++i) out[(i - 1) / VT][(i - 1) % VT] = out[i / VT][i % VT];
        if (++c == VT) c = 0, ++m;
    }
}
