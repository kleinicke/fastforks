// 3x3 implicit-GEMM convolutions over channel slices of a packed NHWC buffer (CUTLASS 2.x API, sm_80-style mma.sync,
// fp16 accumulation) with the residual-dense-block epilogues fused, for the RRDB networks (Real-ESRGAN / ESRGAN), and
// dense 3x3 conv + bias + LeakyReLU(0.2) (FILM), ReLU (InSPyReNet), PReLU (SRVGGNetCompact) or SiLU / the gated
// residual (SPAN).
// Problem size, pixel strides and batch are runtime arguments: nothing is compiled or tuned per size.
//
// A dense block's growth convolutions read the first c channels of a packed [N, H, W, Cp] buffer and write their 32
// channels right behind them. cuDNN copies such a strided input into a contiguous one before every convolution (and
// would copy a strided output too); here the activation iterator reads it in place (pixel stride xs) and the epilogue
// stores into the slice (pixel stride ds). The epilogue (EpilogueWithVisitor, as in cutlass_conv.cu) gets each
// thread's 8-channel fp16 accumulator vectors with their (pixel p, channel n) coordinates:
//   v = acc + bias[n] (fp16, round to nearest)
//   mode 0: d[p*ds + n] = v < 0 ? fp16(scale v) : v      (growth conv + LeakyReLU(0.2); scale 0: ReLU, InSPyReNet)
//   mode 1: o = fp16(scale * v) + r[p*rs + n]; if r2: o = fp16(scale2 * o) + r2[p*r2s + n]; d[p*ds + n] = o
//           (conv5 + the block's scaled residual, and the RRDB's scaled residual for the last block)
//   mode 2: d[p*ds + n] = v < 0 ? v * r[n] (fp16 multiply) : v   (conv + bias + per-channel PReLU, slopes r; rs 0)
//   mode 3: d[p*ds + n] = fp16(v / (1 + exp(-v)))   (conv + bias + SiLU, SPAN; PyTorch's fp16 silu rounding)
//   mode 4: d[p*ds + n] = (v + r[p*rs + n]) * (fp16(sigmoid(v)) - 0.5)   (SPAN's gated residual, sr_ops.span_gate)
//   d2 != null: the result is also stored to d2[p*d2s + n] (the next RRDB's input, kept for its residual)
// The rounding matches sr_ops.bias_leaky_store / scaled_residual / bias_activation applied to an fp16 conv output.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "cutlass/conv/kernel/default_conv2d_fprop.h"
#include "cutlass/conv/kernel/implicit_gemm_convolution.h"
#include "cutlass/conv/device/implicit_gemm_convolution.h"
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/epilogue/threadblock/epilogue_with_visitor.h"

using Hf = cutlass::half_t;
using NHWC = cutlass::layout::TensorNHWC;

extern "C" struct SrArgs {
    int mode;
    float scale, scale2;
    const __half* bias;
    __half* d;
    long long ds;
    const __half* r;
    long long rs;
    const __half* r2;
    long long r2s;
    __half* d2;
    long long d2s;
};

#define H8(v) reinterpret_cast<const __half*>(&(v))

// mode / scales by value: read through a reference to the kernel parameters, every use was a separate load (+6 %
// on realesrgan-x4plus when mode 0 read its slope per element)
// SPAN's modes 3 / 4 in their own function: inlined into epi8's per-element loop they cost the RRDB modes 7 %
// (realesrgan-x4plus 512^2: 214.8 -> 229.1 ms)
__device__ __noinline__ uint4 epi8_span(uint4 acc, uint4 bv, bool gated, const __half* r) {
    __align__(16) __half o[8];
    uint4 rv = make_uint4(0, 0, 0, 0);
    if (gated) rv = *reinterpret_cast<const uint4*>(r);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        __half v = __hadd_rn(H8(acc)[k], H8(bv)[k]);
        float f = __half2float(v);
        if (gated) {
            __half gate = __hsub_rn(__float2half_rn(1.f / (1.f + expf(-f))), __float2half_rn(.5f));
            v = __hmul_rn(__hadd_rn(v, H8(rv)[k]), gate);
        } else {
            v = __float2half_rn(f / (1.f + expf(-f)));
        }
        o[k] = v;
    }
    return *reinterpret_cast<const uint4*>(o);
}

__device__ __noinline__ uint4 epi8(uint4 acc, uint4 bv, int mode, float scale, float scale2, const __half* r,
                                   const __half* r2) {
    if (mode >= 3) return epi8_span(acc, bv, mode == 4, r);
    __align__(16) __half o[8];
    uint4 rv = make_uint4(0, 0, 0, 0), r2v = make_uint4(0, 0, 0, 0);
    if (mode >= 1) {
        rv = *reinterpret_cast<const uint4*>(r);
        if (r2) r2v = *reinterpret_cast<const uint4*>(r2);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        __half v = __hadd_rn(H8(acc)[k], H8(bv)[k]);
        if (mode == 0) {
            if (__half2float(v) < 0.f) v = __float2half_rn(__half2float(v) * scale);  // scale 0: ReLU (-0)
        } else if (mode == 2) {
            if (__half2float(v) < 0.f) v = __hmul_rn(v, H8(rv)[k]);
        } else {
            v = __hadd_rn(__float2half_rn(__half2float(v) * scale), H8(rv)[k]);
            if (r2) v = __hadd_rn(__float2half_rn(__half2float(v) * scale2), H8(r2v)[k]);
        }
        o[k] = v;
    }
    return *reinterpret_cast<const uint4*>(o);
}

template <class OutIt>
struct SrVisitor {
    static int const kIterations = OutIt::kIterations;
    static int const kElementsPerAccess = OutIt::kElementsPerAccess;
    static_assert(kElementsPerAccess == 8, "8 channels per access");
    using ElementAccumulator = Hf;
    using AccumulatorFragment = cutlass::Array<Hf, kElementsPerAccess>;
    using ThreadMap = typename OutIt::ThreadMap;
    struct SharedStorage {};

    SrArgs const& a;
    OutIt it;
    int M, N;

    CUTLASS_DEVICE SrVisitor(SrArgs const& args, typename OutIt::Params const& prm, cutlass::MatrixCoord extent,
                             int thread_idx, cutlass::MatrixCoord tb_offset)
        : a(args), it(prm, nullptr, extent, thread_idx, tb_offset), M(extent.row()), N(extent.column()) {}

    CUTLASS_DEVICE void begin_epilogue() {}
    CUTLASS_DEVICE void begin_step(int) {}
    CUTLASS_DEVICE void begin_row(int) {}
    CUTLASS_DEVICE void end_row(int) {}
    CUTLASS_DEVICE void end_step(int) { ++it; }
    CUTLASS_DEVICE void end_epilogue() {}

    CUTLASS_DEVICE void visit(int, int, int, int frag_idx, AccumulatorFragment const& acc) {
        cutlass::MatrixCoord co = it.thread_start() + ThreadMap::iteration_offset(frag_idx);
        long long p = co.row();
        int n = co.column();
        if (p >= M || n >= N) return;
        uint4 bv = __ldg(reinterpret_cast<const uint4*>(a.bias + n));
        uint4 o = epi8(*reinterpret_cast<const uint4*>(&acc), bv, a.mode, a.scale, a.scale2,
                       a.r ? a.r + p * a.rs + n : nullptr,
                       a.r2 ? a.r2 + p * a.r2s + n : nullptr);
        *reinterpret_cast<uint4*>(a.d + p * a.ds + n) = o;
        if (a.d2) *reinterpret_cast<uint4*>(a.d2 + p * a.d2s + n) = o;
    }
};

template <class TB, class WS, int Stages>
struct Fused {
    using EpiOp = cutlass::epilogue::thread::LinearCombination<Hf, 8, Hf, Hf>;  // only shapes the epilogue
    using Base = typename cutlass::conv::kernel::DefaultConv2dFprop<
        Hf, NHWC, Hf, NHWC, Hf, NHWC, Hf, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, TB, WS,
        cutlass::gemm::GemmShape<16, 8, 16>, EpiOp, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<1>,
        Stages, cutlass::arch::OpMultiplyAdd, cutlass::conv::IteratorAlgorithm::kOptimized>::Kernel;
    using Mma = typename Base::Mma;
    using OutIt = typename Base::Epilogue::OutputTileIterator;
    using Visitor = SrVisitor<OutIt>;
    using Epilogue = typename cutlass::epilogue::threadblock::EpilogueWithVisitorFromExistingEpilogue<
        Visitor, typename Base::Epilogue>::Epilogue;
    union SharedStorage {
        typename Mma::SharedStorage main_loop;
        typename Epilogue::SharedStorage epilogue;
    };
    struct Params {
        typename Base::Params base;
        SrArgs e;
    };
};

template <class F>
__global__ void __launch_bounds__(F::Base::kThreadCount) sr_conv_kernel(typename F::Params const P) {
    using Mma = typename F::Mma;
    extern __shared__ int smem_[];
    auto& ss = *reinterpret_cast<typename F::SharedStorage*>(smem_);
    auto const& prm = P.base;
    typename F::Base::ThreadblockSwizzle sw;
    cutlass::gemm::GemmCoord tile = sw.get_tile_offset(prm.swizzle_log_tile);
    if (prm.grid_tiled_shape.m() <= tile.m() || prm.grid_tiled_shape.n() <= tile.n()) return;
    int thread_idx = threadIdx.x;
    typename Mma::IteratorA iA(prm.iterator_A, prm.problem_size, prm.ptr_A, thread_idx,
                               cutlass::MatrixCoord(tile.m() * Mma::Shape::kM, tile.k() * Mma::Shape::kK));
    typename Mma::IteratorB iB(prm.iterator_B, prm.problem_size, prm.ptr_B, thread_idx,
                               cutlass::MatrixCoord(tile.k() * Mma::Shape::kK, tile.n() * Mma::Shape::kN));
    int warp_idx = cutlass::canonical_warp_idx_sync();
    int lane_idx = threadIdx.x % 32;
    Mma mma(ss.main_loop, thread_idx, warp_idx, lane_idx);
    typename Mma::FragmentC acc;
    acc.clear();
    mma(prm.gemm_k_iterations, acc, iA, iB, acc, prm.gemm_k_iterations_per_channel);
    cutlass::MatrixCoord tb_off(tile.m() * Mma::Shape::kM, tile.n() * Mma::Shape::kN);
    cutlass::MatrixCoord extent(prm.problem_size.N * prm.problem_size.P * prm.problem_size.Q, prm.problem_size.K);
    typename F::Visitor v(P.e, prm.iterator_D, extent, thread_idx, tb_off);
    typename F::Epilogue epi(ss.epilogue, thread_idx, warp_idx, lane_idx);
    epi(v, acc);
}

// cudaFuncSetAttribute is per device: remember the dynamic smem size set for each (kernel, device).
static bool smem_attr(const void* f, int smem, int* done) {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d >= 64) return false;
    if (done[d] >= smem) return true;
    if (cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return false;
    done[d] = smem;
    return true;
}

// x: [N, H, W, >= C] fp16 with pixel stride xs; w: [K, 3, 3, C] packed; output [N, H, W, K] (3x3, padding 1, stride 1)
template <class F>
static int run(const void* x, long long xs, const void* w, int N, int H, int W, int C, int K, SrArgs const& e,
               cudaStream_t s) {
    using Base = typename F::Base;
    cutlass::conv::Conv2dProblemSize p({N, H, W, C}, {K, 3, 3, C}, {1, 1, 1, 1}, {1, 1}, {1, 1}, {N, H, W, K},
                                       cutlass::conv::Mode::kCrossCorrelation, 1);
    NHWC xl(cutlass::make_Coord(int(xs), int(xs * W), int(xs * W * H)));
    typename Base::Arguments args(p, {(Hf*)x, xl}, {(Hf*)w, NHWC::packed({K, 3, 3, C})},
                                  {nullptr, NHWC::packed({N, H, W, K})}, {nullptr, NHWC::packed({N, H, W, K})},
                                  {Hf(1), Hf(0)});
    if (cutlass::conv::device::ImplicitGemmConvolution<Base>::can_implement(args) != cutlass::Status::kSuccess) return 1;
    typename F::Params P{typename Base::Params(args, nullptr), e};
    typename Base::ThreadblockSwizzle sw;
    dim3 grid = sw.get_grid_shape(P.base.grid_tiled_shape);
    int smem = int(sizeof(typename F::SharedStorage));
    static int attr[64] = {};
    if (!smem_attr((const void*)sr_conv_kernel<F>, smem, attr)) return 2;
    sr_conv_kernel<F><<<grid, Base::kThreadCount, smem, s>>>(P);
    return cudaGetLastError() == cudaSuccess ? 0 : 3;
}

template <int M, int N, int K>
using GS = cutlass::gemm::GemmShape<M, N, K>;

// tile configurations (compiled once; the caller picks one from the output width K and pixel count by a fixed rule).
// 0 = -1 (no launch) is kept free so a zeroed config never runs by accident.
extern "C" int sr_conv3x3(int cfg, const void* x, long long xs, const void* w, int N, int H, int W, int C, int K,
                          const SrArgs* e, void* stream) {
    if (xs > 0x7fffffffLL / (long long)W / (long long)H) return 1;  // 32-bit strides in the CUTLASS layout
    cudaStream_t s = (cudaStream_t)stream;
    switch (cfg) {
        // K = 32 (growth convs)
        case 1: return run<Fused<GS<128, 32, 64>, GS<32, 32, 64>, 4>>(x, xs, w, N, H, W, C, K, *e, s);
        case 2: return run<Fused<GS<256, 32, 32>, GS<64, 32, 32>, 4>>(x, xs, w, N, H, W, C, K, *e, s);
        case 3: return run<Fused<GS<128, 32, 32>, GS<32, 32, 32>, 5>>(x, xs, w, N, H, W, C, K, *e, s);
        // K = 64 (conv5, conv_body)
        case 4: return run<Fused<GS<128, 64, 32>, GS<32, 32, 32>, 4>>(x, xs, w, N, H, W, C, K, *e, s);
        case 5: return run<Fused<GS<128, 64, 64>, GS<64, 32, 64>, 3>>(x, xs, w, N, H, W, C, K, *e, s);
        case 6: return run<Fused<GS<64, 64, 64>, GS<32, 32, 64>, 4>>(x, xs, w, N, H, W, C, K, *e, s);
        case 7: return run<Fused<GS<256, 64, 32>, GS<64, 32, 32>, 3>>(x, xs, w, N, H, W, C, K, *e, s);
        case 9: return run<Fused<GS<128, 64, 32>, GS<32, 64, 32>, 4>>(x, xs, w, N, H, W, C, K, *e, s);
        // K >= 128 (FILM's feature pyramid)
        case 8: return run<Fused<GS<256, 128, 32>, GS<64, 64, 32>, 3>>(x, xs, w, N, H, W, C, K, *e, s);
    }
    return -1;
}
