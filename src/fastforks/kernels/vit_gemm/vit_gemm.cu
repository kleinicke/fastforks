// Fused fp16 GEMMs for ViT blocks with RoPE and SwiGLU (DINOv3): the dpt_fused GEMM with two more epilogues.
// Build needs CUTLASS v4.7.1 (cb42473) headers (tools/build_kernels.py --cutlass).
//
// CUTLASS 2.x threadblock GEMM (sm_80-style mma.sync, fp16 accumulation), compiled once: the problem size is a runtime
// argument. The caller picks a tile configuration by a fixed rule. Each thread finishes 8 consecutive accumulator
// columns n .. n + 7 of a row p from registers:
//
//   v = (acc + bias[n]) * scale[n] + res[p, n]                     (every term optional), then by mode:
//   0 plain   y[p, n] = v
//   1 swiglu  the weight rows come in groups of 4 gate rows then the same 4 up rows (columns n .. n + 3 = gate,
//             n + 4 .. n + 7 = up of outputs n / 2 .. n / 2 + 3):  y[p, n / 2 + k] = silu(g_k) * u_k
//             (g, u rounded to fp16 first, silu in fp32 rounded to fp16, product in fp16: the fastforks swiglu kernel)
//   3 geglu   as swiglu with the exact (erf) GELU: y[p, n / 2 + k] = gelu(g_k) * u_k
//   4 gelu    y[p, n] = gelu(v) (v rounded to fp16 first, the exact GELU in fp32: a Linear then nn.GELU in fp16)
//   2 rope    columns [0, 2 cw) are q | k heads of 64 dims with each head's rows permuted so that the 8 columns at
//             8 j hold dims 4 j .. 4 j + 3 and 32 + 4 j .. 32 + 4 j + 3; the rest (v) is plain. Token t = p % ntok
//             (np = t - npre): np >= 0 rotates the pair (x1, x2) of dims (d, 32 + d) by cs[np] (fp32 [ntok - npre, 2,
//             32]: cos | sin), q also times qs; prefix tokens (np < 0) only scale q. Written back to the plain dims
//             (the fastbb rope_qk_h kernel).
//
// y may alias res (in-place residual): each thread loads the residual vectors of a step before writing them.
// x [M, K] (row stride lda), w [N, K] row-major. Requirements (checked, status 1 otherwise): K, lda, row strides % 8 == 0,
// 16-byte aligned pointers. Status: 0 ran, 1 geometry not supported, 2 / 3 CUDA error, -1 unknown configuration.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "cutlass/gemm/kernel/default_gemm.h"
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/epilogue/threadblock/epilogue_with_visitor.h"

using Hf = cutlass::half_t;

struct EpiArgs {
    const __half* bias;  // [N] or null
    const float* scale;  // [N] or null (applied to acc + bias, before the residual)
    const __half* res;   // [M, lres] or null
    int lres;
    __half* y;
    int ldy;
    int mode;           // 0 plain, 1 swiglu, 2 rope, 3 geglu, 4 gelu
    const float* cs;    // rope: fp32 [ntok - npre, 2, 32]
    int ntok, npre, cw;  // rope: tokens per sequence, prefix tokens, q (= k) width
    float qs;           // rope: q scale
};

static bool al16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; }

static bool epi_ok(EpiArgs const& e, int N) {
    if (!e.y || !al16(e.y) || !al16(e.bias) || !al16(e.scale) || !al16(e.res)) return false;
    if (N % 8 || e.ldy % 8 || (e.res && e.lres % 8)) return false;
    switch (e.mode) {
        case 0: return e.ldy >= N;
        case 4: return !e.res && e.ldy >= N;
        case 1:
        case 3: return !e.res && e.ldy >= N / 2 && (e.ldy % 4) == 0;
        case 2: return e.cs && al16(e.cs) && e.cw > 0 && e.cw % 64 == 0 && N >= 2 * e.cw && e.ntok > 0 && e.npre >= 0 &&
                       e.npre <= e.ntok && e.ldy >= N;
    }
    return false;
}

template <class OutIt, class Acc>
struct Visitor {
    static int const kIterations = OutIt::kIterations;
    static int const kElementsPerAccess = OutIt::kElementsPerAccess;
    static_assert(kElementsPerAccess == 8, "8 channels per access");
    using ElementAccumulator = Acc;
    using AccumulatorFragment = cutlass::Array<Acc, kElementsPerAccess>;
    using ThreadMap = typename OutIt::ThreadMap;
    struct SharedStorage {};
    static int const kFrags = ThreadMap::Iterations::kCount;

    EpiArgs const& a;
    OutIt it;
    int M, N;
    uint4 pr[kFrags];

    CUTLASS_DEVICE Visitor(EpiArgs const& args, typename OutIt::Params const& prm, cutlass::MatrixCoord extent,
                           int thread_idx, cutlass::MatrixCoord tb_offset)
        : a(args), it(prm, nullptr, extent, thread_idx, tb_offset), M(extent.row()), N(extent.column()) {}

    CUTLASS_DEVICE void begin_epilogue() {}
    CUTLASS_DEVICE void begin_step(int) {
        if (!a.res) return;
#pragma unroll
        for (int i = 0; i < kFrags; ++i) {
            cutlass::MatrixCoord co = it.thread_start() + ThreadMap::iteration_offset(i);
            long long p = co.row();
            int n = co.column();
            if (p < M && n < N) pr[i] = *reinterpret_cast<const uint4*>(a.res + p * a.lres + n);
        }
    }
    CUTLASS_DEVICE void begin_row(int) {}
    CUTLASS_DEVICE void end_row(int) {}
    CUTLASS_DEVICE void end_step(int) { ++it; }
    CUTLASS_DEVICE void end_epilogue() {}

    CUTLASS_DEVICE void visit(int, int, int, int frag_idx, AccumulatorFragment const& acc) {
        cutlass::MatrixCoord co = it.thread_start() + ThreadMap::iteration_offset(frag_idx);
        long long p = co.row();
        int n = co.column();
        if (p >= M || n >= N) return;
        float v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = float(acc[k]);
        if (a.bias) {  // each test once per 8 channels, not per element (Orin: the per-element tests cost 20 % of a GEMM)
            __align__(16) __half bv[8];
            *reinterpret_cast<uint4*>(bv) = __ldg(reinterpret_cast<const uint4*>(a.bias + n));
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] += __half2float(bv[k]);
        }
        if (a.scale) {
            float4 s0 = __ldg(reinterpret_cast<const float4*>(a.scale + n));
            float4 s1 = __ldg(reinterpret_cast<const float4*>(a.scale + n) + 1);
            v[0] *= s0.x; v[1] *= s0.y; v[2] *= s0.z; v[3] *= s0.w; v[4] *= s1.x; v[5] *= s1.y; v[6] *= s1.z; v[7] *= s1.w;
        }
        if (a.res) {
            const __half* rv = reinterpret_cast<const __half*>(&pr[frag_idx]);
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] += __half2float(rv[k]);
        }
        __align__(16) __half o[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) o[k] = __float2half(v[k]);
        if (a.mode == 4) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                float g = __half2float(o[k]);
                o[k] = __float2half_rn(0.5f * g * (1.f + erff(g * 0.70710678118654752f)));
            }
        }
        if (a.mode == 1 || a.mode == 3) {  // SwiGLU / GEGLU: o[0..3] gate, o[4..7] up
            __align__(8) __half g4[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float g = __half2float(o[k]);
                float act = a.mode == 1 ? g / (1.f + expf(-g)) : 0.5f * g * (1.f + erff(g * 0.70710678118654752f));
                g4[k] = __hmul(__float2half_rn(act), o[k + 4]);
            }
            *reinterpret_cast<uint2*>(a.y + p * a.ldy + n / 2) = *reinterpret_cast<const uint2*>(g4);
            return;
        }
        if (a.mode == 2 && n < 2 * a.cw) {  // RoPE on q / k: o[0..3] dims d.., o[4..7] dims 32 + d..
            int sec = n >= a.cw;
            int w = n - sec * a.cw;
            int d = (w & 63) >> 1;
            int np = int(p % a.ntok) - a.npre;
            float m = sec ? 1.f : a.qs;
            __align__(8) __half o1[4];
            __align__(8) __half o3[4];
            if (np < 0) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    o1[k] = __float2half_rn(__half2float(o[k]) * m);
                    o3[k] = __float2half_rn(__half2float(o[k + 4]) * m);
                }
            } else {
                float4 c = __ldg(reinterpret_cast<const float4*>(a.cs + (long long)np * 64 + d));
                float4 s = __ldg(reinterpret_cast<const float4*>(a.cs + (long long)np * 64 + 32 + d));
                float cc[4] = {c.x, c.y, c.z, c.w}, ss[4] = {s.x, s.y, s.z, s.w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float x1 = __half2float(o[k]), x2 = __half2float(o[k + 4]);
                    o1[k] = __float2half_rn((x1 * cc[k] - x2 * ss[k]) * m);
                    o3[k] = __float2half_rn((x2 * cc[k] + x1 * ss[k]) * m);
                }
            }
            __half* dst = a.y + p * a.ldy + sec * a.cw + (w & ~63) + d;
            *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(o1);
            *reinterpret_cast<uint2*>(dst + 32) = *reinterpret_cast<const uint2*>(o3);
            return;
        }
        *reinterpret_cast<uint4*>(a.y + p * a.ldy + n) = *reinterpret_cast<const uint4*>(o);
    }
};

template <int M, int N, int K>
using GS = cutlass::gemm::GemmShape<M, N, K>;

// cudaFuncSetAttribute is per device: remember the dynamic smem size set for each (kernel, device).
static bool smem_attr(const void* f, int smem, int* done) {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d >= 64) return false;
    if (done[d] >= smem) return true;
    if (cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return false;
    done[d] = smem;
    return true;
}

// ---------------------------------------------------------------- GEMM y[M, N] = epilogue(x[M, K] @ w[N, K]^T)
template <class TB, class WS, int Stages, int Swz, class Acc = Hf>
struct FusedGemm {
    using EpiOp = cutlass::epilogue::thread::LinearCombination<Hf, 8, Acc, Acc>;
    using Base = typename cutlass::gemm::kernel::DefaultGemm<
        Hf, cutlass::layout::RowMajor, 8, Hf, cutlass::layout::ColumnMajor, 8, Hf, cutlass::layout::RowMajor, Acc,
        cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, TB, WS, cutlass::gemm::GemmShape<16, 8, 16>, EpiOp,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<Swz>, Stages, false,
        cutlass::arch::OpMultiplyAdd>::GemmKernel;
    using Mma = typename Base::Mma;
    using OutIt = typename Base::Epilogue::OutputTileIterator;
    using V = Visitor<OutIt, Acc>;
    using Epilogue = typename cutlass::epilogue::threadblock::EpilogueWithVisitorFromExistingEpilogue<
        V, typename Base::Epilogue>::Epilogue;
    union SharedStorage {
        typename Mma::SharedStorage main_loop;
        typename Epilogue::SharedStorage epilogue;
    };
    struct Params {
        cutlass::gemm::GemmCoord problem, grid_tiled;
        int swizzle_log_tile, gemm_k_iterations;
        typename Mma::IteratorA::Params pA;
        typename Mma::IteratorB::Params pB;
        typename OutIt::Params pD;
        const Hf* A;
        const Hf* B;
        EpiArgs e;
    };
};

template <class F>
__global__ void __launch_bounds__(F::Mma::WarpCount::kCount * 32) vit_gemm_kernel(typename F::Params const P) {
    using Mma = typename F::Mma;
    extern __shared__ int smem_[];
    auto& ss = *reinterpret_cast<typename F::SharedStorage*>(smem_);
    typename F::Base::ThreadblockSwizzle sw;
    cutlass::gemm::GemmCoord tile = sw.get_tile_offset(P.swizzle_log_tile);
    if (P.grid_tiled.m() <= tile.m() || P.grid_tiled.n() <= tile.n()) return;
    int thread_idx = threadIdx.x;
    cutlass::MatrixCoord tbA(tile.m() * Mma::Shape::kM, 0), tbB(0, tile.n() * Mma::Shape::kN);
    typename Mma::IteratorA iA(P.pA, const_cast<Hf*>(P.A), {P.problem.m(), P.problem.k()}, thread_idx, tbA);
    typename Mma::IteratorB iB(P.pB, const_cast<Hf*>(P.B), {P.problem.k(), P.problem.n()}, thread_idx, tbB);
    int warp_idx = cutlass::canonical_warp_idx_sync();
    int lane_idx = threadIdx.x % 32;
    Mma mma(ss.main_loop, thread_idx, warp_idx, lane_idx);
    typename Mma::FragmentC acc;
    acc.clear();
    mma(P.gemm_k_iterations, acc, iA, iB, acc);
    cutlass::MatrixCoord tb_off(tile.m() * Mma::Shape::kM, tile.n() * Mma::Shape::kN);
    typename F::V v(P.e, P.pD, cutlass::MatrixCoord(P.problem.m(), P.problem.n()), thread_idx, tb_off);
    typename F::Epilogue epi(ss.epilogue, thread_idx, warp_idx, lane_idx);
    epi(v, acc);
}

template <class F>
static int run_gemm(int M, int N, int K, const void* x, int lda, const void* w, EpiArgs const& e, cudaStream_t st) {
    using Mma = typename F::Mma;
    typename F::Params P;
    P.problem = cutlass::gemm::GemmCoord(M, N, K);
    typename F::Base::ThreadblockSwizzle sw;
    P.grid_tiled = sw.get_tiled_shape(P.problem, {Mma::Shape::kM, Mma::Shape::kN, Mma::Shape::kK}, 1);
    P.swizzle_log_tile = sw.get_log_tile(P.grid_tiled);
    P.gemm_k_iterations = (K + Mma::Shape::kK - 1) / Mma::Shape::kK;
    P.pA = typename Mma::IteratorA::Params(cutlass::layout::RowMajor(lda));
    P.pB = typename Mma::IteratorB::Params(cutlass::layout::ColumnMajor(K));
    P.pD = typename F::OutIt::Params(cutlass::layout::RowMajor(N));
    P.A = (const Hf*)x;
    P.B = (const Hf*)w;
    P.e = e;
    dim3 grid = sw.get_grid_shape(P.grid_tiled);
    int smem = int(sizeof(typename F::SharedStorage));
    static int attr[64] = {};
    if (!smem_attr((const void*)vit_gemm_kernel<F>, smem, attr)) return 2;
    vit_gemm_kernel<F><<<grid, Mma::WarpCount::kCount * 32, smem, st>>>(P);
    return cudaGetLastError() == cudaSuccess ? 0 : 3;
}

extern "C" int vit_gemm(int cfg, int M, int N, int K, const void* x, int lda, const void* w, const EpiArgs* e,
                        void* stream) {
    if (M <= 0 || K % 8 || lda % 8 || lda < K || !al16(x) || !al16(w) || !epi_ok(*e, N)) return 1;
    cudaStream_t s = (cudaStream_t)stream;
    switch (cfg) {
        case 0: return run_gemm<FusedGemm<GS<128, 128, 32>, GS<32, 64, 32>, 3, 8>>(M, N, K, x, lda, w, *e, s);
        case 1: return run_gemm<FusedGemm<GS<128, 128, 32>, GS<64, 64, 32>, 4, 8>>(M, N, K, x, lda, w, *e, s);
        case 2: return run_gemm<FusedGemm<GS<128, 64, 32>, GS<32, 32, 32>, 4, 8>>(M, N, K, x, lda, w, *e, s);
        case 3: return run_gemm<FusedGemm<GS<64, 64, 32>, GS<32, 32, 32>, 5, 8>>(M, N, K, x, lda, w, *e, s);
        case 4: return run_gemm<FusedGemm<GS<128, 256, 32>, GS<64, 64, 32>, 3, 8>>(M, N, K, x, lda, w, *e, s);
    }
    return -1;
}
