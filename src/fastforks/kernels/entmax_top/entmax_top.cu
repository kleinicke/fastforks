// Sorted top-512 of float32 rows for FlexGlue's 1.5-entmax readout. Per row: the 512 largest values v in descending
// order as (v * t - vmax) / 2 with vmax = v_max * t (t the head's temperature, a device scalar), vmax, and the index of
// the first maximum, in the bits of torch.topk(x, 512) followed by the float32 PyTorch ops (each product and difference
// rounded on its own, no FMA). One 256-thread block a row.
// SPDX-License-Identifier: Apache-2.0
// Order: torch.topk's total order on float32 (NaN largest, +0 above -0), the usual order-preserving key. Values are
// those of the top 512 whatever the order of equal keys; the index is the smallest among the maxima, as torch.topk's
// stable gather + sort returns first (checked against torch.topk in tests/test_entmax_top.py).

namespace {
constexpr int THREADS = 256, WARPS = THREADS / 32, K = 512;

__device__ __forceinline__ unsigned key_of(float v) {
    const unsigned x = __float_as_uint(v);
    return v == v ? x ^ ((x & 0x80000000u) ? 0xffffffffu : 0x80000000u) : 0xffffffffu;
}

__device__ __forceinline__ float value_of(unsigned key) {
    return __uint_as_float(key ^ ((key & 0x80000000u) ? 0x80000000u : 0xffffffffu));
}

// Keys of real values are >= key_of(-inf) = 0x007fffff > 0, so 0 marks an empty slot and loses every comparison.
template <int PER>
__device__ __forceinline__ void top512(const float* __restrict__ scores, int len, const float* __restrict__ scale,
                                       float* __restrict__ ys, float* __restrict__ vmax, long long* __restrict__ index) {
    __shared__ unsigned hist[256];
    __shared__ unsigned cand[K];
    __shared__ unsigned warp_key[WARPS];
    __shared__ int warp_index[WARPS];
    __shared__ unsigned picked_prefix, picked_rank, n_greater;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const long long row = blockIdx.x;
    const float* x = scores + row * len;

    unsigned key[PER];
    unsigned best = 0u;
    int best_i = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int i = tid + j * THREADS;
        key[j] = i < len ? key_of(__ldg(x + i)) : 0u;
        if (key[j] > best) {  // ascending i per thread: the first maximum
            best = key[j];
            best_i = i;
        }
    }
#pragma unroll
    for (int d = 16; d > 0; d /= 2) {
        const unsigned other = __shfl_down_sync(0xffffffffu, best, d);
        const int other_i = __shfl_down_sync(0xffffffffu, best_i, d);
        if (other > best || (other == best && other_i < best_i)) {
            best = other;
            best_i = other_i;
        }
    }
    if (lane == 0) {
        warp_key[warp] = best;
        warp_index[warp] = best_i;
    }

    // radix select of the K-th largest key, 8 bits a pass from the top: `rank` counts down within the keys that match
    // `prefix` on the bits above `shift`
    unsigned prefix = 0u, mask = 0u, rank = K;
#pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0u;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < PER; ++j)
            if (key[j] != 0u && (key[j] & mask) == prefix)
                atomicAdd(&hist[(key[j] >> shift) & 255u], 1u);
        __syncthreads();
        if (warp == 0) {  // lane l holds bins 255 - 8 l ... 248 - 8 l, a scan over the lanes from the top
            unsigned c[8], sum = 0u;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                c[e] = hist[255 - 8 * lane - e];
                sum += c[e];
            }
            unsigned inclusive = sum;
#pragma unroll
            for (int d = 1; d < 32; d *= 2) {
                const unsigned t = __shfl_up_sync(0xffffffffu, inclusive, d);
                if (lane >= d)
                    inclusive += t;
            }
            unsigned above = inclusive - sum;
            if (above < rank && rank <= inclusive) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (rank <= above + c[e]) {
                        picked_prefix = prefix | ((255u - 8u * lane - e) << shift);
                        picked_rank = rank - above;
                        break;
                    }
                    above += c[e];
                }
            }
        }
        __syncthreads();
        prefix = picked_prefix;
        rank = picked_rank;
        mask |= 255u << shift;
    }
    const unsigned kth = prefix;  // `rank` copies of it close the top K

    if (tid == 0)
        n_greater = 0u;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const bool take = key[j] > kth;
        const unsigned ballot = __ballot_sync(0xffffffffu, take);
        unsigned base = 0u;
        if (lane == 0 && ballot)
            base = atomicAdd(&n_greater, __popc(ballot));
        base = __shfl_sync(0xffffffffu, base, 0);
        if (take)
            cand[base + __popc(ballot & ((1u << lane) - 1u))] = key[j];
    }
    __syncthreads();
    for (int e = K - rank + tid; e < K; e += THREADS)
        cand[e] = kth;
    __syncthreads();

    // bitonic sort, descending
#pragma unroll 1
    for (int size = 2; size <= K; size *= 2) {
#pragma unroll 1
        for (int stride = size / 2; stride > 0; stride /= 2) {
            const int lo = 2 * stride * (tid / stride) + tid % stride, hi = lo + stride;
            const unsigned a = cand[lo], b = cand[hi];
            if ((a < b) == ((lo & size) == 0)) {
                cand[lo] = b;
                cand[hi] = a;
            }
            __syncthreads();
        }
    }

    const float t = *scale;
    const float top = __fmul_rn(value_of(cand[0]), t);
    float* y = ys + row * K;
    for (int e = tid; e < K; e += THREADS)
        y[e] = __fmul_rn(__fsub_rn(__fmul_rn(value_of(cand[e]), t), top), 0.5f);
    if (tid == 0) {
        best = warp_key[0];
        best_i = warp_index[0];
        for (int w = 1; w < WARPS; ++w)
            if (warp_key[w] > best || (warp_key[w] == best && warp_index[w] < best_i)) {
                best = warp_key[w];
                best_i = warp_index[w];
            }
        vmax[row] = top;
        index[row] = best_i;
    }
}
}  // namespace

// rows of len floats, 512 < len <= 4096 / 8192
extern "C" __global__ void __launch_bounds__(THREADS) entmax_top512_4k(const float* __restrict__ scores, int len,
    const float* __restrict__ scale, float* __restrict__ ys, float* __restrict__ vmax, long long* __restrict__ index) {
    top512<16>(scores, len, scale, ys, vmax, index);
}

extern "C" __global__ void __launch_bounds__(THREADS) entmax_top512_8k(const float* __restrict__ scores, int len,
    const float* __restrict__ scale, float* __restrict__ ys, float* __restrict__ vmax, long long* __restrict__ index) {
    top512<32>(scores, len, scale, ys, vmax, index);
}
