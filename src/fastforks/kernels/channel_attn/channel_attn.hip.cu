// Channel attention for AMD GPUs: the products of `gram` on the matrix instructions of RDNA 3 (`../hip/wmma.h`).
#include "channel_attn.cu"
#include "wmma.h"

typedef _Float16 Words16 __attribute__((vector_size(32), aligned(4)));

// `gram` of a share of the tokens by one wave, or by two that halve q's channels past 64. Both factors have a token per row: tiles of 16
// tokens and 16 channels are transposed here. Grid (heads * groups, shares, batch). Channels past d of the last tile belong to another
// head: they are read (c >= 16) and not written.
template <int D>
DEVICE void gram_wave(const __half* t, float* part, int64_t sb, int64_t sn, int n, int c, int d, int share) {
    constexpr int GROUPS = D > 64 ? 2 : 1, QT = D / GROUPS / 16, KT = D / 16;
    const int lane = threadIdx.x & 15, up = upper() ? 1 : 0, head = blockIdx.x / GROUPS, q0 = blockIdx.x % GROUPS * QT * 16;
    const int first = blockIdx.y * share, last = min(first + share, n);
    const Global q = (Global)t + blockIdx.z * sb + head * d;
    Float8 sum[QT][KT];
    float nq[QT], nk[KT];
#pragma unroll
    for (int i = 0; i < QT; ++i) {
        nq[i] = 0.f;
#pragma unroll
        for (int j = 0; j < KT; ++j) sum[i][j] = Float8{}, nk[j] = 0.f;
    }
    auto channels = [&](Global from, bool in, float& norm) {  // the lane's channel of 16 tokens
        const Half16 v = transpose(in ? Half16(*(GLOBAL Words16*)from) : Half16{});
#pragma unroll
        for (int e = 0; e < 16; ++e) norm = fmaf((float)v[e], (float)v[e], norm);
        return v;
    };
    for (int from = first; from < last; from += 16) {
        const bool in = from + lane < last;
        const Global token = q + int64_t(min(from + lane, last - 1)) * sn;
        Half16 b[KT];
#pragma unroll
        for (int j = 0; j < KT; ++j) b[j] = channels(token + c + j * 16, in, nk[j]);
#pragma unroll
        for (int i = 0; i < QT; ++i) {
            const Half16 a = channels(token + q0 + i * 16, in, nq[i]);
#pragma unroll
            for (int j = 0; j < KT; ++j) sum[i][j] = multiply(a, b[j], sum[i][j]);
        }
    }
    const int size = d * d + 2 * d;
    part += (int64_t(blockIdx.z * (gridDim.x / GROUPS) + head) * gridDim.y + blockIdx.y) * size;
#pragma unroll
    for (int i = 0; i < QT; ++i) {
        const int own = q0 + i * 16 + lane;
        if (!up && own < d) part[d * d + own] = nq[i];
#pragma unroll
        for (int j = 0; j < KT; ++j) {
            const int x = j * 16 + lane;
            if (i == 0 && q0 == 0 && !up && x < d) part[d * d + d + x] = nk[j];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int y = q0 + i * 16 + 2 * e + up;
                if (x < d && y < d) part[y * d + x] = sum[i][j][e];
            }
        }
    }
}

#define GRAM_AMD(D)                                                                                                               \
    extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(32, 32))) void gram##D##_amd(                                \
        const __half* t, float* part, int64_t sb, int64_t sn, int n, int c, int d, int share) {                                   \
        gram_wave<D>(t, part, sb, sn, n, c, d, share);                                                                            \
    }
GRAM_AMD(16) GRAM_AMD(32) GRAM_AMD(48) GRAM_AMD(64) GRAM_AMD(96)
