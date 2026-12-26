// The top-30 softmax readout of a video memory: for every query (a row of fp16 scores over the memory's tokens) the
// 30 largest scores, their softmax and the sum of those tokens' fp16 values with it. One 256-thread block a query.
// Scores are read once, 2048 at a time; those that reach the 30th largest so far wait in shared memory until they are
// many enough to select among them again. Softmax and sum in fp32.
// SPDX-License-Identifier: Apache-2.0
// Keys are the score's order-preserving bits above the complement of the token's index, so all are different and equal
// scores go to the first tokens; NaN is the largest (as torch.topk). Tokens up to `len`, the row's padding is not read
// into the result.

#include <cuda_fp16.h>

namespace {
constexpr int THREADS = 256, K = 30;
constexpr int PER = 8, STEP = THREADS * PER;  // scores a thread and a block read at a time
constexpr int HOLD = 512;                     // candidates kept before a selection
constexpr int SLOTS = (HOLD + STEP) / THREADS;

template <typename Key>
struct Bits;
template <>
struct Bits<unsigned> {  // up to 65536 tokens
    static constexpr int INDEX = 16;
};
template <>
struct Bits<unsigned long long> {
    static constexpr int INDEX = 32;
};

template <typename Key>
__device__ __forceinline__ Key key_of(unsigned h, unsigned index) {
    constexpr int I = Bits<Key>::INDEX;
    const unsigned v = (h & 0x7fffu) > 0x7c00u ? 0xffffu : h ^ ((h & 0x8000u) ? 0xffffu : 0x8000u);
    return ((Key)v << I) | (Key)(~index & (unsigned)((((unsigned long long)1) << I) - 1));
}

template <typename Key>
__device__ __forceinline__ float value_of(Key key) {
    const unsigned v = (unsigned)(key >> Bits<Key>::INDEX);
    __half_raw h;
    h.x = (unsigned short)(v ^ ((v & 0x8000u) ? 0x8000u : 0xffffu));
    return __half2float(__half(h));
}

template <typename Key>
__device__ __forceinline__ unsigned index_of(Key key) {
    return ~(unsigned)key & (unsigned)((((unsigned long long)1) << Bits<Key>::INDEX) - 1);
}

template <typename Key>
__device__ __forceinline__ void readout(const __half* __restrict__ scores, const __half* __restrict__ values,
                                        __half* __restrict__ out, int len, int ld, int channels) {
    __shared__ Key held[HOLD + STEP];
    __shared__ Key best[K];
    __shared__ float weight[K];
    __shared__ unsigned hist[256];
    __shared__ unsigned count, picked_bin, picked_rank, picked_all;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const long long row = blockIdx.x;
    const uint4* x = (const uint4*)(scores + row * ld);

    Key least = 0;  // a candidate's smallest key: 30 of the scores so far reach it
    if (tid == 0)
        count = 0u;
    __syncthreads();
#pragma unroll 1
    for (int start = 0; start < len; start += STEP) {
        const int i = start + tid * PER;
        Key key[PER];
        unsigned take = 0u;
        if (i < len) {
            const uint4 v = __ldg(x + i / PER);
            const unsigned w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                key[j] = key_of<Key>((w[j / 2] >> (16 * (j % 2))) & 0xffffu, i + j);
                take |= (unsigned)(key[j] >= least && i + j < len) << j;
            }
        }
        if (__ballot_sync(0xffffffffu, take != 0u)) {
            const unsigned mine = __popc(take);
            unsigned upto = mine;
#pragma unroll
            for (int d = 1; d < 32; d *= 2) {
                const unsigned t = __shfl_up_sync(0xffffffffu, upto, d);
                if (lane >= d)
                    upto += t;
            }
            unsigned at = 0u;
            if (lane == 31)
                at = atomicAdd(&count, upto);
            at = __shfl_sync(0xffffffffu, at, 31) + upto - mine;
#pragma unroll
            for (int j = 0; j < PER; ++j)
                if (take >> j & 1u)
                    held[at++] = key[j];
        }
        __syncthreads();
        const unsigned n = count;
        __syncthreads();
        if (n <= K || (n <= HOLD && start + STEP < len))
            continue;

        // radix select, 8 bits a pass from the top: `rank` counts down within the keys that match `prefix`; done when
        // all keys of the picked bin are wanted (at the latest with the last bits, as all keys are different)
        Key prefix = 0;
        unsigned rank = K;
#pragma unroll 1
        for (int shift = 8 * (int)sizeof(Key) - 8; shift >= 0; shift -= 8) {
            hist[tid] = 0u;
            __syncthreads();
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
                const unsigned e = tid + s * THREADS;
                if (e < n) {
                    const Key k = held[e];
                    if (shift == 8 * (int)sizeof(Key) - 8 || (k >> (shift + 8)) == (prefix >> (shift + 8)))
                        atomicAdd(&hist[(unsigned)(k >> shift) & 255u], 1u);
                }
            }
            __syncthreads();
            if (warp == 0) {  // lane l holds bins 255 - 8 l ... 248 - 8 l, a scan over the lanes from the top
                unsigned c[8], sum = 0u;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    c[e] = hist[255 - 8 * lane - e];
                    sum += c[e];
                }
                unsigned upto = sum;
#pragma unroll
                for (int d = 1; d < 32; d *= 2) {
                    const unsigned t = __shfl_up_sync(0xffffffffu, upto, d);
                    if (lane >= d)
                        upto += t;
                }
                unsigned above = upto - sum;
                if (above < rank && rank <= upto) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        if (rank <= above + c[e]) {
                            picked_bin = 255u - 8u * lane - e;
                            picked_rank = rank - above;
                            picked_all = rank == above + c[e];
                            break;
                        }
                        above += c[e];
                    }
                }
            }
            __syncthreads();
            prefix |= (Key)picked_bin << shift;
            rank = picked_rank;
            const bool all = picked_all;
            __syncthreads();
            if (all)
                break;
        }
        least = prefix;

        if (tid == 0)
            count = 0u;
        __syncthreads();
#pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            const unsigned e = tid + s * THREADS;
            if (e < n) {
                const Key k = held[e];
                if (k >= least)
                    best[atomicAdd(&count, 1u)] = k;
            }
        }
        __syncthreads();
        if (tid < K)
            held[tid] = best[tid];
        __syncthreads();
    }

    // by rank: the sum's order does not depend on which thread was first
    if (tid < K) {
        const Key k = held[tid];
        int above = 0;
#pragma unroll 1
        for (int e = 0; e < K; ++e)
            above += held[e] > k;
        best[above] = k;
    }
    __syncthreads();
    if (tid < K)
        weight[tid] = expf(value_of(best[tid]) - value_of(best[0]));
    __syncthreads();
    float total = 0.f;
#pragma unroll 1
    for (int e = 0; e < K; ++e)
        total += weight[e];
    const float scale = 1.f / total;

#pragma unroll 1
    for (int c = 2 * tid; c < channels; c += 2 * THREADS) {
        float2 sum = make_float2(0.f, 0.f);
#pragma unroll 10
        for (int e = 0; e < K; ++e) {
            const float2 v = __half22float2(*(const __half2*)(values + (long long)index_of(best[e]) * channels + c));
            sum.x = fmaf(weight[e], v.x, sum.x);
            sum.y = fmaf(weight[e], v.y, sum.y);
        }
        *(__half2*)(out + row * channels + c) = __float22half2_rn(make_float2(sum.x * scale, sum.y * scale));
    }
}
}  // namespace

// rows of `ld` (a multiple of 8) fp16 scores, the first `len` >= 30 count; values [len, channels], channels even
extern "C" __global__ void __launch_bounds__(THREADS) top30_64k(const __half* __restrict__ scores,
    const __half* __restrict__ values, __half* __restrict__ out, int len, int ld, int channels) {
    readout<unsigned>(scores, values, out, len, ld, channels);
}

extern "C" __global__ void __launch_bounds__(THREADS) top30(const __half* __restrict__ scores,
    const __half* __restrict__ values, __half* __restrict__ out, int len, int ld, int channels) {
    readout<unsigned long long>(scores, values, out, len, ld, channels);
}
