"""Channels-last Winograd 3x3 stride-1 convolution on Apple MLX (`fastforks.shared.mlx_graph`, kernels mode).

MLX's dense 3x3 convolution is an implicit GEMM that runs at about 3.5 TFLOPS, slower than Metal Performance Shaders.
The Winograd form needs 2.25x (F(2,3)) or 4x (F(4,3)) fewer multiplications and runs as three dispatches:

1. `_IN`: every `(m+2) x (m+2)` input tile is transformed (`B^T d B`) into `(m+2)^2` rows of a `[freq, tiles, Cin]`
   matrix;
2. `mx.matmul`: one `[tiles, Cin] x [Cin, Cout]` GEMM per frequency (the transformed weights are constants, made once);
3. `_OUT`: the inverse transform (`A^T M A`) with bias, activation and an optional residual add in one pass.

Transforms and epilogue run in float32 registers; the tile matrices are stored in the activation dtype, so the
float16 result is a little less exact than the direct convolution's (F(4,3) about 4e-3 relative RMS, F(2,3) 7e-4).
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.mlx import metal_kernel, mx, runtime_sizes

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

_MATS = {
    2: {
        "BT": [[1, 0, -1, 0], [0, 1, 1, 0], [0, -1, 1, 0], [0, 1, 0, -1]],
        "G": [[1, 0, 0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0, 0, 1]],
        "AT": [[1, 1, 1, 0], [0, 1, -1, -1]],
    },
    4: {
        "BT": [
            [4, 0, -5, 0, 1, 0],
            [0, -4, -4, 1, 1, 0],
            [0, 4, -4, -1, 1, 0],
            [0, -2, -1, 2, 1, 0],
            [0, 2, -1, -2, 1, 0],
            [0, 4, 0, -5, 0, 1],
        ],
        "G": [
            [1 / 4, 0, 0],
            [-1 / 6, -1 / 6, -1 / 6],
            [-1 / 6, 1 / 6, -1 / 6],
            [1 / 24, 1 / 12, 1 / 6],
            [1 / 24, -1 / 12, 1 / 6],
            [0, 0, 1],
        ],
        "AT": [[1, 1, 1, 1, 1, 0], [0, 1, -1, 2, -2, 0], [0, 1, 1, 4, 4, 0], [0, 1, -1, 8, -8, 1]],
    },
}
TILES = tuple(_MATS)
_G_SCALE = {2: 2, 4: 24}  # the least factor that makes `G` integral
CV = 2  # channels per thread: the transform keeps (m+2)^2 vectors of this width in registers
_TG = 256  # threads per threadgroup
_MIN_C = 16  # fewer channels: the transforms cost more than they save
_WIDE_C = 64  # from this many channels on a small image still wins (see `supported`)
_MIN_D = 2  # depth slices of the 3x3x3 form
_MIN_VOXELS = 1024  # smaller volumes: launch cost dominates


def _header(m: int) -> str:
    def arr(a: Sequence[Sequence[float]]) -> str:
        return "{" + ",".join(f"{float(v)!r}f" for r in a for v in r) + "}"

    return (
        '#define UR _Pragma("clang loop unroll(full)")\n'
        f"constant constexpr float BT[] = {arr(_MATS[m]['BT'])};\n"
        f"constant constexpr float AT[] = {arr(_MATS[m]['AT'])};\n"
    )


_IN_SRC = """
    const int H = sz[0], W = sz[1], TH = sz[2], TW = sz[3], NT = sz[4];
    constexpr int A = MO + 2, CC = C / CV, NK = K3 ? 3 : 1;
    uint cv = thread_position_in_grid.x, tx = thread_position_in_grid.y, tyn = thread_position_in_grid.z;
    if (cv >= NK * CC) return;
    // K3: the 3x3x3 convolution reads each depth slice `sd = d + kd - 1` for kd = 0..2, one channel block each
    uint kd = cv / CC, cc = cv % CC;
    uint ty = tyn % TH, nd = tyn / TH;
    int sd = K3 ? int(nd % D) + int(kd) - 1 : 0;
    uint n = K3 ? (nd / D) * D + uint(sd) : nd;
    bool dok = !K3 || (sd >= 0 && sd < D);
    int ih0 = int(ty + r0[0]) * MO - 1, iw0 = int(tx) * MO - 1;
    typedef vec<float, CV> F;
    F d[A][A];
    // the sizes are runtime values: step pointers by row / tap strides (indexing every tap by them was 10 % slower)
    const int rs = (W / UP) * CC;
    const device vec<T, CV>* xv = (const device vec<T, CV>*)x + (size_t(n) * (H / UP) * rs + cc);
    UR for (int i = 0; i < A; ++i) {
        int ih = ih0 + i;
        bool okh = dok && ih >= 0 && ih < H;
        const device vec<T, CV>* row = xv + ih / UP * rs;
        UR for (int j = 0; j < A; ++j) {
            int iw = iw0 + j;
            d[i][j] = okh && iw >= 0 && iw < W ? F(row[iw / UP * CC]) : F(0);
        }
    }
    F t[A][A];
    UR for (int i = 0; i < A; ++i) UR for (int j = 0; j < A; ++j) {
        F s = F(0);
        UR for (int k = 0; k < A; ++k) s += BT[i * A + k] * d[k][j];
        t[i][j] = s;
    }
    size_t tile = (size_t(nd) * TH + ty) * TW + tx;
    const uint fs = uint(NT) * (NK * CC);
    device vec<T, CV>* vv = (device vec<T, CV>*)v + (tile * (NK * CC) + cv);
    UR for (int i = 0; i < A; ++i) UR for (int j = 0; j < A; ++j) {
        F s = F(0);
        UR for (int k = 0; k < A; ++k) s += BT[j * A + k] * t[i][k];
        *vv = vec<T, CV>(s * (1.0f / float(SC)));
        vv += fs;
    }
"""

_OUT_SRC = """
    const int H = sz[0], W = sz[1], TH = sz[2], TW = sz[3], NT = sz[4], BH = sz[5];
    constexpr int A = MO + 2;
    uint cv = thread_position_in_grid.x, tx = thread_position_in_grid.y, tyn = thread_position_in_grid.z;
    if (cv >= CO / CV) return;
    uint ty = tyn % TH, n = tyn / TH;
    size_t tile = (size_t(n) * TH + ty) * TW + tx;
    typedef vec<float, CV> F;
    const device vec<T, CV>* mv = (const device vec<T, CV>*)m + (tile * (CO / CV) + cv);
    const size_t fs = size_t(NT) * (CO / CV);
    F mm[A][A];
    UR for (int f = 0; f < A * A; ++f, mv += fs) mm[f / A][f % A] = F(*mv) * float(SC);
    F t[MO][A];
    UR for (int i = 0; i < MO; ++i) UR for (int j = 0; j < A; ++j) {
        F s = F(0);
        UR for (int k = 0; k < A; ++k) s += AT[i * A + k] * mm[k][j];
        t[i][j] = s;
    }
    F bias = F(((const device vec<T, CV>*)b)[cv]);
    const int row0 = int(r0[0]) * MO;
    F slope = F(((const device vec<T, CV>*)a)[cv]);
    device vec<T, CV>* ov = (device vec<T, CV>*)out;
    const device vec<T, CV>* rv = (const device vec<T, CV>*)r;
    UR for (int i = 0; i < MO; ++i) {
        int ol = int(ty) * MO + i, oh = row0 + ol;
        if (oh >= H) continue;
        UR for (int j = 0; j < MO; ++j) {
            int ow = int(tx) * MO + j;
            if (ow >= W) continue;
            F s = bias;
            UR for (int k = 0; k < A; ++k) s += AT[j * A + k] * t[i][k];
            size_t at = (size_t(n) * H + oh) * (W * (CO / CV)) + ow * (CO / CV) + cv;
            if (ACT == 1) s = max(s, F(0));
            else if (ACT == 2) s = select(s * slope, s, s > F(0));
            if (RES) s += F(rv[at]);
            ov[(size_t(n) * BH + ol) * (W * (CO / CV)) + ow * (CO / CV) + cv] = vec<T, CV>(s);
        }
    }
"""

_K: dict[int, tuple[Callable[..., list[mx.array]], Callable[..., list[mx.array]]]] = {}


def _scale(m: int, dtype: mx.Dtype) -> int:
    """Float16 range guard: `v` and the GEMM output are stored divided by this, the output transform multiplies it back.

    F(4,3)'s input transform grows a tile up to 100x (|B^T| row sums 10), so float16 activations above ~650 overflowed;
    F(2,3) grows 4x. Powers of two: exact in any dtype.
    """
    if dtype != mx.float16:
        return 1
    return 32 if m == 4 else 4


_GEMM_SRC = """
    // one simdgroup per RB * 8 rows of A and all N columns: 8x8 MMA with float32 accumulators, operands straight from
    // device memory (B is small and cached)
    const int NT = sz[0];
    uint f = threadgroup_position_in_grid.z;
    uint row0 = (threadgroup_position_in_grid.x * SGS + simdgroup_index_in_threadgroup) * RB * 8;
    const device T* ap = a + (size_t(f) * NT + row0) * K;
    const device T* bp = b + size_t(f) * K * N;
    simdgroup_float8x8 acc[RB][N / 8];
    for (int i = 0; i < RB; ++i) for (int j = 0; j < N / 8; ++j) acc[i][j] = simdgroup_float8x8(0.0f);
    for (int k = 0; k < K; k += 8) {
        simdgroup_matrix<T, 8, 8> am[RB], bm[N / 8];
        for (int i = 0; i < RB; ++i) simdgroup_load(am[i], ap + i * 8 * K + k, K);
        for (int j = 0; j < N / 8; ++j) simdgroup_load(bm[j], bp + k * N + j * 8, N);
        for (int i = 0; i < RB; ++i) for (int j = 0; j < N / 8; ++j)
            simdgroup_multiply_accumulate(acc[i][j], am[i], bm[j], acc[i][j]);
    }
    device T* op = out + (size_t(f) * NT + row0) * N;
    for (int i = 0; i < RB; ++i) for (int j = 0; j < N / 8; ++j) {
        simdgroup_matrix<T, 8, 8> o;
        o.thread_elements()[0] = T(acc[i][j].thread_elements()[0]);
        o.thread_elements()[1] = T(acc[i][j].thread_elements()[1]);
        simdgroup_store(o, op + i * 8 * N + j * 8, N);
    }
"""
_GEMM_RB, _GEMM_SGS, _GEMM_N = 4, 4, 32  # rows per simdgroup / 8, simdgroups per threadgroup, columns it serves
_gemm_kernel: list[Callable[..., list[mx.array]]] = []


def _matmul(v: mx.array, u: mx.array) -> mx.array:
    """`v @ u` of the batched `[freq, tiles, Cin] x [freq, Cin, Cout]` GEMM.

    `mx.matmul` reaches only about 1.5 TFLOPS with 32 output channels (against 4 with 64): a hand-written MMA kernel
    doubles that, for the narrow dense-block convs of the RRDB nets. Used where the tile count fills its row blocks.
    """
    f, nt, k = v.shape
    n = u.shape[2]
    if n != _GEMM_N or k % 8 or nt % (_GEMM_RB * 8 * _GEMM_SGS) or v.dtype != u.dtype or os.environ.get("FF_NO_GEMM32"):
        return mx.matmul(v, u)
    if not _gemm_kernel:
        _gemm_kernel.append(
            metal_kernel(
                name="conv_wino_gemm32",
                input_names=["a", "b", "sz"],
                output_names=["out"],
                source=_GEMM_SRC,
                header="#include <metal_simdgroup_matrix>\n",
            )
        )
    return _gemm_kernel[0](
        inputs=[v, u, runtime_sizes(nt, f)],
        template=[("T", v.dtype), ("K", k), ("N", n), ("RB", _GEMM_RB), ("SGS", _GEMM_SGS)],
        grid=(nt // (_GEMM_RB * 8 * _GEMM_SGS) * _GEMM_SGS * 32, 1, f),
        threadgroup=(_GEMM_SGS * 32, 1, 1),
        output_shapes=[(f, nt, n)],
        output_dtypes=[v.dtype],
    )[0]


def _kernels(m: int) -> tuple[Callable[..., list[mx.array]], Callable[..., list[mx.array]]]:
    if m not in _K:
        _K[m] = (
            metal_kernel(
                name=f"conv_wino{m}_in",
                input_names=["x", "r0", "sz"],
                output_names=["v"],
                source=_IN_SRC,
                header=_header(m),
            ),
            metal_kernel(
                name=f"conv_wino{m}_out",
                input_names=["m", "b", "a", "r", "r0", "sz"],
                output_names=["out"],
                source=_OUT_SRC,
                header=_header(m),
            ),
        )
    return _K[m]


# The transform of a float16 kernel on the GPU, exact: with `kron(G, G)` scaled to integers and the float16 weights as
# integer multiples of 2^-24, each sum fits 64 bits; the quotient by `_G_SCALE^2` is rounded to float32 once (half to
# even), which is what the float64 route of `weights` gives (its sums are exact too, and a quotient by 9 below 2^53 is
# never close enough to a float32 midpoint for the two roundings to differ).
_WEIGHTS_SRC = """
    constexpr int A = MO + 2;
    const int C = sz[0], O = sz[1];
    uint i = thread_position_in_grid.x;
    uint c = i / O, o = i % O;
    long v[9];
    ushort special = 0, minus = 0;
    UR for (int j = 0; j < 9; ++j) {
        ushort h = as_type<ushort>(w[(size_t(o) * 9 + j) * C + c]);
        int e = (h >> 10) & 31;
        long a = e ? long(1024 + (h & 1023)) << (e - 1) : long(h & 1023);
        v[j] = (h & 0x8000) ? -a : a;
        special |= ushort(e == 31);
        minus |= ushort((h >> 15) << j);
    }
    const size_t fs = size_t(C) * O;
    UR for (int f = 0; f < A * A; ++f) {
        long s = 0;
        UR for (int j = 0; j < 9; ++j) s += long(GG[f * 9 + j]) * v[j];
        // an all-zero sum keeps the float sum's sign: -0 only if all nine products are -0
        float r = (minus ^ NEG[f]) == 511 ? -0.0f : 0.0f;
        if (s != 0) {
            ulong n = ulong(s < 0 ? -s : s);
            uint hi = uint(n >> 32);
            int bits = hi ? 64 - int(clz(hi)) : 32 - int(clz(uint(n)));
            int up = max(0, 36 - bits);  // at least 32 quotient bits: 24 kept, the rest and the remainder round
            n <<= up;
            // n / ODD in 32-bit steps (ODD is 1 or 9): a 64-bit division is emulated and took 4x the whole kernel
            uint nh = uint(n >> 32), nl = uint(n);
            uint qh = nh / ODD;
            uint x1 = ((nh - qh * ODD) << 16) | (nl >> 16), q1 = x1 / ODD;
            uint x0 = ((x1 - q1 * ODD) << 16) | (nl & 0xffff), q0 = x0 / ODD;
            ulong q = (ulong(qh) << 32) | (ulong(q1) << 16) | ulong(q0);
            bool sticky = x0 != q0 * ODD;
            hi = uint(q >> 32);
            int drop = (hi ? 64 - int(clz(hi)) : 32 - int(clz(uint(q)))) - 24;
            uint kept = uint(q >> drop);
            ulong rest = q & ((1ul << drop) - 1), half_ = 1ul << (drop - 1);
            // float16: round to odd here, so that the cast below rounds the exact value once (a float32 tie broken
            // towards even first can land on the float16 midpoint and go to the farther neighbour)
            if (HALF) kept |= uint(sticky || rest != 0);
            else if (rest > half_ || (rest == half_ && (sticky || (kept & 1)))) ++kept;
            r = ldexp(float(kept), drop - up - 24 - TWOS);
            if (s < 0) r = -r;
        }
        if (special) {  // infinities and NaNs: as the float arithmetic spreads them
            r = 0.0f;
            UR for (int j = 0; j < 9; ++j) r += float(GG[f * 9 + j]) * float(w[(size_t(o) * 9 + j) * C + c]);
            r /= float(ODD << TWOS);
        }
        u[f * fs + i] = U(r);
    }
"""
_WK: dict[int, Callable[..., list[mx.array]]] = {}


def _integer_kron(m: int) -> np.ndarray:
    """`kron(G, G) * _G_SCALE^2`, `[(m+2)^2, 9]`: integers."""
    gm = np.rint(np.array(_MATS[m]["G"], dtype=np.float64) * _G_SCALE[m])
    return np.kron(gm, gm)


def _weights_half(w: mx.array, m: int, dtype: mx.Dtype) -> mx.array:
    """`weights` of a float16 kernel by `_WEIGHTS_SRC` (the same bits, without the float64 host copies)."""
    twos = ((_G_SCALE[m] ** 2) & -(_G_SCALE[m] ** 2)).bit_length() - 1
    if m not in _WK:
        kron = _integer_kron(m)
        table = ",".join(str(int(v)) for v in kron.ravel())
        signs = ",".join(str(sum(1 << j for j, v in enumerate(row) if np.signbit(v))) for row in kron)
        _WK[m] = metal_kernel(
            name=f"conv_wino{m}_weights",
            input_names=["w", "sz"],
            output_names=["u"],
            source=_WEIGHTS_SRC,
            header=(
                '#define UR _Pragma("clang loop unroll(full)")\n'
                f"constant constexpr int GG[] = {{{table}}};\nconstant constexpr ushort NEG[] = {{{signs}}};\n"
            ),
        )
    o, _, _, c = w.shape
    a = m + 2
    return _WK[m](
        inputs=[w, runtime_sizes(c, o)],
        template=[
            ("U", dtype),
            ("MO", m),
            ("TWOS", twos),
            ("ODD", _G_SCALE[m] ** 2 >> twos),
            ("HALF", dtype == mx.float16),
        ],
        grid=(c * o, 1, 1),
        threadgroup=(min(c * o, 256), 1, 1),
        output_shapes=[(a * a, c, o)],
        output_dtypes=[dtype],
    )[0]


def weights(w: mx.array, m: int, dtype: mx.Dtype, *, lazy: bool = False) -> mx.array:
    """Winograd-domain weights `[(m+2)^2, Cin, Cout]` from an OHWI 3x3 kernel (`G g G^T` in float64, then rounded).

    A float16 kernel is transformed on the GPU (`_weights_half`, bit-identical): this runs at the first call, and the
    host route took about 0.1 s for VGG-16. Otherwise one float64 GEMM with `G` scaled to integers: its sums are exact,
    so each value is rounded once whatever order the BLAS adds in, and it is several times faster than a three-operand
    `einsum` (a large share of a first load).

    The result is evaluated before it returns; `lazy=True` leaves that to the caller's next `mx.eval` (the same values),
    which spares a GPU round trip per layer when a net transforms dozens of them in its first call.
    """
    o, kh, kw, c = w.shape
    if w.dtype == mx.float16 and (kh, kw) == (3, 3) and c * o >= _MIN_C * _MIN_C:
        out = _weights_half(w, m, dtype)
    else:
        g = np.array(w.astype(mx.float32), dtype=np.float64)
        scale = _G_SCALE[m]
        u = _integer_kron(m) @ g.transpose(1, 2, 3, 0).reshape(kh * kw, c * o) / (scale * scale)
        a = m + 2
        # to float16 straight from float64: through float32 a value can be rounded twice, to the farther neighbour
        via = np.float16 if dtype == mx.float16 else np.float32
        out = mx.array(u.reshape(a * a, c, o).astype(via)).astype(dtype)
    if not lazy:
        mx.eval(out)
    return out


def weights_graph(w: mx.array, m: int, dtype: mx.Dtype) -> mx.array:
    """`weights(w, m, dtype)` as MLX ops (float32 `kron(G, G)` GEMM), for a weight that may be a graph node.

    Computed inside the replayed graph on every call instead of held: a large layer's transformed weights (4x the
    kernel for F(4,3)) then cost one layer's transient, not their size for the life of the model. float32 accumulation,
    so the result differs from `weights` (float64) by float32 rounding only.
    """
    o, kh, kw, c = w.shape
    gm = np.array(_MATS[m]["G"], dtype=np.float64)
    kron = mx.array(np.kron(gm, gm).astype(np.float32))  # [(a, b), (i, j)]
    wm = mx.transpose(w.astype(mx.float32), (1, 2, 3, 0)).reshape(kh * kw, c * o)
    return mx.matmul(kron, wm).reshape((m + 2) ** 2, c, o).astype(dtype)


def supported(x_shape: tuple[int, ...], cout: int) -> bool:
    """Whether `conv3x3` handles an NHWC input of this shape (channels even) and is likely to beat `mx.conv2d`.

    Measured with chained layers (launch cost amortised): 16-32 channels need a large image (`h*w >= 48^2`); from 64
    channels on it wins as soon as the layer has about 2^25 multiply-adds per tap (`h*w*cin*cout`: 256 channels at
    24^2, 128 at 48^2, 512 at 16^2), and not below (64 channels at 32^2 ties, 128 at 32^2 loses).
    """
    _, h, w, cin = x_shape
    if cin % CV or cout % CV or cin < _MIN_C or cout < _MIN_C:
        return False
    return h * w >= 48 * 48 or (min(cin, cout) >= _WIDE_C and h * w * cin * cout >= 1 << 25)


def supported3d(x_shape: tuple[int, ...], cout: int, itemsize: int = 2, cap: int | None = None) -> bool:
    """Whether `conv3d` handles an NDHWC input of this shape (even channels, at least 16) within its memory cap.

    The 3x3x3 form materialises the transformed input with the three depth taps stacked (`36 x tiles x 3*Cin`) and the
    product (`36 x tiles x Cout`), about 10 activations' worth; layers whose two tensors exceed `_BAND_BYTES` fall back
    to `mx.conv3d` (whose own temporaries are tiny), so the extra memory stays bounded per layer; `cap` replaces the
    default `_BAND_BYTES` (the stereo cost volumes).
    """
    n, d, h, w, cin = x_shape
    if cin % CV or cout % CV or cin < _MIN_C or cout < _MIN_C or d < _MIN_D or d * h * w < _MIN_VOXELS:
        return False
    tiles = n * d * -(-h // 4) * -(-w // 4)
    return 36 * tiles * (3 * cin + cout) * itemsize <= (_BAND_BYTES if cap is None else cap)


_BAND_BYTES = (
    int(os.environ.get("FF_BAND_MB", "192")) << 20
)  # target size of one band's transformed activations: bounds the peak of huge images


def _wide(a: mx.array) -> mx.array:
    """`a` padded to 16 elements: MLX binds a few bytes as `constant`, which the kernels' `device` casts reject."""
    return a if a.size >= 16 else mx.concatenate([a.reshape(-1), mx.zeros((16 - a.size,), a.dtype)])


def _as(a: mx.array, dtype: mx.Dtype) -> mx.array:
    """`a` in the activation dtype.

    The kernels read bias, slope and residual as `T`: an fp16 bias under fp32 activations (the fp32 islands of an fp16
    net) would be reinterpreted, not converted.
    """
    return a if a.dtype == dtype else a.astype(dtype)


def _band(x: mx.array, u: mx.array, bias, m, act, slope, residual, r0: int, bth: int, up: int = 1):  # noqa: ANN001, ANN202, PLR0913
    n, h, wd, c = x.shape
    h, wd = h * up, wd * up
    a = m + 2
    co = u.shape[2]
    tw = -(-wd // m)
    nt = n * bth * tw
    bh = min(bth * m, h - r0 * m)
    k_in, k_out = _kernels(m)
    off = mx.array([r0], dtype=mx.uint32)
    tx = min(_TG // (c // CV), tw) if c // CV < _TG else 1
    v = k_in(
        inputs=[x, off, runtime_sizes(h, wd, bth, tw, nt)],
        template=[
            ("T", x.dtype),
            ("C", c),
            ("MO", m),
            ("SC", _scale(m, x.dtype)),
            ("CV", CV),
            ("K3", 0),
            ("D", 1),
            ("UP", up),
        ],
        grid=(c // CV, tw, n * bth),
        threadgroup=(min(c // CV, 256), max(1, tx), 1),
        output_shapes=[(a * a, nt, c)],
        output_dtypes=[x.dtype],
    )[0]
    p = _matmul(v, u)
    zero = mx.zeros((co,), dtype=x.dtype)
    txo = min(_TG // (co // CV), tw) if co // CV < _TG else 1
    return k_out(
        inputs=[
            p,
            _as(bias, x.dtype) if bias is not None else zero,
            _as(slope, x.dtype) if slope is not None else zero,
            _as(residual, x.dtype) if residual is not None else zero,
            off,
            runtime_sizes(h, wd, bth, tw, nt, bh),
        ],
        template=[
            ("T", x.dtype), ("CO", co), ("MO", m), ("SC", _scale(m, x.dtype)), ("CV", CV), ("ACT", act),
            ("RES", residual is not None),
        ],
        grid=(co // CV, tw, n * bth),
        threadgroup=(min(co // CV, 256), max(1, txo), 1),
        output_shapes=[(n, bh, wd, co)],
        output_dtypes=[x.dtype],
    )[0]  # fmt: skip


def weights3d(w: mx.array, m: int, dtype: mx.Dtype) -> mx.array:
    """Winograd-domain weights `[(m+2)^2, 3*Cin, Cout]` of an ODHWI 3x3x3 kernel (the depth taps stacked along K)."""
    return mx.concatenate([weights(w[:, kd], m, dtype) for kd in range(3)], axis=1)


def conv3d(
    x: mx.array,
    u: mx.array,
    bias: mx.array | None = None,
    *,
    act: int = 0,
    slope: mx.array | None = None,
) -> mx.array:
    """NDHWC 3x3x3 convolution, stride 1, zero padding 1, with `u = weights3d(..., 4, dtype)`, F(4,3) per depth slice.

    Output slice `d` needs input slices `d-1, d, d+1`: the input transform writes them side by side along the channel
    axis (zeros past the ends) so a single batched GEMM with `K = 3*Cin` sums the three taps; the inverse transform
    (with bias and `act` as in `conv3x3`) runs per slice. The whole volume is one band: see `supported3d` for the cap.
    """
    n, d, h, wd, c = x.shape
    m = 4
    co = u.shape[2]
    th, tw = -(-h // m), -(-wd // m)
    nt = n * d * th * tw
    k_in, k_out = _kernels(m)
    off = mx.array([0], dtype=mx.uint32)
    c3 = 3 * c
    tx = min(_TG // (c3 // CV), tw) if c3 // CV < _TG else 1
    v = k_in(
        inputs=[x.reshape(n * d, h, wd, c), off, runtime_sizes(h, wd, th, tw, nt)],
        template=[
            ("T", x.dtype), ("C", c), ("MO", m), ("SC", _scale(m, x.dtype)), ("CV", CV), ("K3", 1), ("D", d), ("UP", 1),
        ],
        grid=(c3 // CV, tw, n * d * th),
        threadgroup=(min(c3 // CV, 256), max(1, tx), 1),
        output_shapes=[(36, nt, c3)],
        output_dtypes=[x.dtype],
    )[0]  # fmt: skip
    p = mx.matmul(v, u)
    zero = mx.zeros((co,), dtype=x.dtype)
    txo = min(_TG // (co // CV), tw) if co // CV < _TG else 1
    y = k_out(
        inputs=[
            p,
            _as(bias, x.dtype) if bias is not None else zero,
            _as(slope, x.dtype) if slope is not None else zero,
            zero,
            off,
            runtime_sizes(h, wd, th, tw, nt, h),
        ],
        template=[
            ("T", x.dtype), ("CO", co), ("MO", m), ("SC", _scale(m, x.dtype)), ("CV", CV), ("ACT", act), ("RES", False),
        ],
        grid=(co // CV, tw, n * d * th),
        threadgroup=(min(co // CV, 256), max(1, txo), 1),
        output_shapes=[(n * d, h, wd, co)],
        output_dtypes=[x.dtype],
    )[0]  # fmt: skip
    return y.reshape(n, d, h, wd, co)


def conv3x3(  # noqa: PLR0913
    x: mx.array,
    u: mx.array,
    bias: mx.array | None = None,
    *,
    m: int = 4,
    act: int = 0,
    slope: mx.array | None = None,
    residual: mx.array | None = None,
    bands: int | None = None,
    up: int = 1,
) -> mx.array:
    """NHWC 3x3 convolution, stride 1, zero padding 1, with `u = weights(...)`; bias, activation and residual fused.

    `up`: the convolution of the input's `up`-times nearest upsampling (read through the index, never materialised).

    `act`: 0 none, 1 ReLU, 2 PReLU with the per-channel `slope` `[Cout]` (a LeakyReLU is a PReLU with a constant slope).
    `bands`: the image is processed in this many bands of tile rows (default: as many as keep one band's transformed
    activations under `_BAND_BYTES`): the transformed tensors of a huge image never exist whole.
    """
    n, h, wd, c = x.shape
    h, wd = h * up, wd * up
    th = -(-h // m)
    if bands is None:
        v_bytes = (m + 2) ** 2 * n * th * -(-wd // m) * max(c, u.shape[2]) * x.dtype.size
        bands = max(1, v_bytes // _BAND_BYTES)
    bands = min(bands, th)
    bth = -(-th // bands)
    outs = [_band(x, u, bias, m, act, slope, residual, r0, min(bth, th - r0), up) for r0 in range(0, th, bth)]
    return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=1)


# ---- direct convolution for few channels --------------------------------------------------------------------------
# MLX's implicit GEMM runs a conv with 3-32 input channels at full resolution at about 1 TFLOPS (RIFE's 16 -> 16 at
# 576x960: 2.6 ms, MPS 0.95; its 28 -> 16 stride-2 head at 1152x1920: 8.1 ms, MPS 4.2). This kernel register-blocks
# PX output pixels of a row x COB output channels per thread, reads each input row segment once per (kh, channel
# block) and the weights as uniform loads, accumulating in float32.
_DIRECT_SRC = """
    const int H = sz[0], W = sz[1], OH = sz[2], OW = sz[3];
    constexpr int XW = (PX - 1) * SW + (KW - 1) * DW + 1;
    constexpr int CB = C / CV, QB = COB / 4;
    uint cob = thread_position_in_grid.x, oxb = thread_position_in_grid.y, nh = thread_position_in_grid.z;
    if (cob >= CO / COB || oxb * PX >= OW) return;
    uint n = nh / OH, oy = nh % OH;
    int ox0 = int(oxb) * PX;
    float4 acc[PX][QB];
    UR for (int q = 0; q < QB; ++q) {
        uint c4 = (cob * QB + q) * 4;  // b / a: element reads (MLX may place small arrays in constant memory)
        float4 bb = HASB ? float4(b[c4], b[c4 + 1], b[c4 + 2], b[c4 + 3]) : float4(0);
        UR for (int p = 0; p < PX; ++p) acc[p][q] = bb;
    }
    const device vec<T, CV>* xv = (const device vec<T, CV>*)x;
    const device vec<T, 4>* wv = (const device vec<T, 4>*)w;
    int ix0 = ox0 * SW - PW;
    UR for (int kh = 0; kh < KH; ++kh) {
        int iy = int(oy) * SH - PH + kh * DH;
        if (iy < 0 || iy >= H) continue;
        size_t row = (size_t(n) * H + iy) * W;
        for (int cb = 0; cb < CB; ++cb) {
            vec<float, CV> xr[XW];
            UR for (int j = 0; j < XW; ++j) {
                int ix = ix0 + j;
                xr[j] = (ix >= 0 && ix < W) ? vec<float, CV>(xv[(row + ix) * CB + cb]) : vec<float, CV>(0);
            }
            UR for (int kw = 0; kw < KW; ++kw) UR for (int cc = 0; cc < CV; ++cc) {
                size_t wo = ((size_t(kh * KW + kw) * C + cb * CV + cc) * CO) / 4 + cob * QB;
                UR for (int q = 0; q < QB; ++q) {
                    float4 wq = float4(wv[wo + q]);
                    UR for (int p = 0; p < PX; ++p) acc[p][q] += xr[p * SW + kw * DW][cc] * wq;
                }
            }
        }
    }
    device vec<T, 4>* ov = (device vec<T, 4>*)out;
    UR for (int p = 0; p < PX; ++p) {
        int ox = ox0 + p;
        if (ox >= OW) break;
        size_t o = ((size_t(n) * OH + oy) * OW + ox) * (CO / 4) + cob * QB;
        UR for (int q = 0; q < QB; ++q) {
            float4 s = acc[p][q];
            if (RES) s += float4(((const device vec<T, 4>*)r)[o + q]);
            if (ACT == 1) s = max(s, 0.0f);
            else if (ACT == 2) {
                uint c4 = (cob * QB + q) * 4;
                s = select(s * float4(a[c4], a[c4 + 1], a[c4 + 2], a[c4 + 3]), s, s > 0.0f);
            }
            ov[o + q] = vec<T, 4>(s);
        }
    }
"""
_DIRECT: list[object] = []
DIRECT_MAX_CIN = 32  # wider inputs: MLX's GEMM (or Winograd) is as fast or faster


def direct_supported(cin: int, cout: int, k: tuple[int, int], stride: tuple[int, int]) -> bool:
    """Whether `direct` takes a dense conv of `cin -> cout` channels, kernel `k`, `stride` and is likely faster.

    Measured (M1 Pro, fp16, single image, 288x480 .. 1280x1280): 2-2.4x faster than `mx.conv2d` for 3-28 input
    channels at stride 2 (to 48 outputs) and for 16 at stride 1 (to 32 outputs); 32 -> 32 at stride 1 ties and 48 or
    more channels lose, as do 7x7 stems with 64 outputs.
    """
    if cout % 4 or k[0] * k[1] > 9 or k[0] * k[1] == 1:
        return False
    if stride == (2, 2):
        return cin <= DIRECT_MAX_CIN and cout <= 48
    return stride == (1, 1) and cin <= 16 and cout <= 32


def direct(  # noqa: PLR0913
    x: mx.array,
    w: mx.array,
    bias: mx.array | None,
    stride: tuple[int, int],
    padding: tuple[int, int],
    dilation: tuple[int, int] = (1, 1),
    *,
    act: int = 0,
    slope: mx.array | None = None,
    residual: mx.array | None = None,
) -> mx.array:
    """NHWC dense convolution with an OHWI kernel `w`, bias, `residual` add and `act` (as in `conv3x3`) fused.

    Float32 accumulation; the residual is added before the activation.

    Odd input channel counts are zero-padded to a multiple of 4 (a 3-channel image stem).
    """
    if not _DIRECT:
        _DIRECT.append(
            metal_kernel(
                name="conv_direct",
                input_names=["x", "w", "b", "a", "r", "sz"],
                output_names=["out"],
                source=_DIRECT_SRC,
                header='#define UR _Pragma("clang loop unroll(full)")\n',
            )
        )
    n, h, wd, c = x.shape
    co, kh, kw, _ = w.shape
    wt = mx.transpose(w, (1, 2, 3, 0))  # [KH, KW, C, CO]: one output-channel vector per (tap, input channel)
    if c % 2:
        cp = -(-c // 4) * 4
        x = mx.pad(x, [(0, 0), (0, 0), (0, 0), (0, cp - c)])
        wt = mx.pad(wt, [(0, 0), (0, 0), (0, cp - c), (0, 0)])
        c = cp
    oh = (h + 2 * padding[0] - dilation[0] * (kh - 1) - 1) // stride[0] + 1
    ow = (wd + 2 * padding[1] - dilation[1] * (kw - 1) - 1) // stride[1] + 1
    cob = 8 if co % 8 == 0 else 4
    px = 2
    ncb, owb = co // cob, -(-ow // px)
    zero = mx.zeros((co,), dtype=x.dtype)
    return _DIRECT[0](  # ty: ignore[call-non-callable]
        inputs=[
            x,
            _as(wt, x.dtype),
            _wide(_as(bias, x.dtype) if bias is not None else zero),
            _wide(_as(slope, x.dtype) if slope is not None else zero),
            _wide(_as(residual, x.dtype) if residual is not None else zero),
            runtime_sizes(h, wd, oh, ow),
        ],
        template=[
            ("T", x.dtype), ("C", c), ("CO", co), ("KH", kh), ("KW", kw),
            ("SH", stride[0]), ("SW", stride[1]), ("PH", padding[0]), ("PW", padding[1]), ("DH", dilation[0]),
            ("DW", dilation[1]), ("PX", px), ("COB", cob), ("CV", 4 if c % 4 == 0 else 2), ("HASB", bias is not None),
            ("ACT", act), ("RES", residual is not None),
        ],
        grid=(ncb, owb, n * oh),
        threadgroup=(ncb, max(1, min(owb, _TG // ncb)), 1),
        output_shapes=[(n, oh, ow, co)],
        output_dtypes=[x.dtype],
    )[0]  # fmt: skip


# Fused Winograd F(2,3) for the same narrow convs: one simdgroup handles 8 tiles of 2x2 outputs of one tile row, builds
# their 16 transformed frequency matrices in threadgroup memory, multiplies each by the weights of its frequency on MMA
# tiles and folds the products straight into 4 output fragments (the inverse transform is +-1 sums), so nothing
# but the input and the output touches device memory. A dilation `D` is a plain conv on each of the D x D interleaved
# sub-images.
_WINO_SRC = """
    const int H = sz[0], W = sz[1], TYS = sz[2], TXS = sz[3];
    constexpr int NB = COP / 8, KC = C / 8, CSV = C;
    uint lane = thread_index_in_simdgroup, sgi = simdgroup_index_in_threadgroup;
    uint tile0 = (threadgroup_position_in_grid.x * SGS + sgi) * 8;
    uint ty = threadgroup_position_in_grid.y % TYS;
    uint n = threadgroup_position_in_grid.y / TYS / D, ry = threadgroup_position_in_grid.y / TYS % D;
    uint rx = threadgroup_position_in_grid.z;
    if (tile0 >= TXS) return;
    threadgroup T vs[SGS][16 * 8 * CSV];
    threadgroup T* v = vs[sgi];
    for (uint it = lane; it < 8 * (C / 4); it += 32) {
        uint t = it / (C / 4), cp = it % (C / 4);
        int tx = int(tile0 + t);
        float4 d[4][4];
        UR for (int a = 0; a < 4; ++a) UR for (int b = 0; b < 4; ++b) {
            int Y = int(ry) + D * (2 * int(ty) - 1 + a), X = int(rx) + D * (2 * tx - 1 + b);
            bool ok = Y >= 0 && Y < H && X >= 0 && X < W && tx < TXS;
            d[a][b] = ok ? float4(*(const device vec<T, 4>*)(x + ((size_t(n) * H + Y) * W + X) * C + cp * 4))
                         : float4(0);
        }
        float4 r[4][4];
        UR for (int b = 0; b < 4; ++b) {
            r[0][b] = d[0][b] - d[2][b];
            r[1][b] = d[1][b] + d[2][b];
            r[2][b] = d[2][b] - d[1][b];
            r[3][b] = d[1][b] - d[3][b];
        }
        UR for (int a = 0; a < 4; ++a) {
            float4 s[4] = {r[a][0] - r[a][2], r[a][1] + r[a][2], r[a][2] - r[a][1], r[a][1] - r[a][3]};
            UR for (int b = 0; b < 4; ++b)
                *(threadgroup vec<T, 4>*)(v + ((a * 4 + b) * 8 + t) * CSV + cp * 4) =
                    vec<T, 4>(s[b] * (1.0f / float(SC)));
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 acc[4][NB];
    UR for (int o = 0; o < 4; ++o) UR for (int j = 0; j < NB; ++j) acc[o][j] = simdgroup_float8x8(0.0f);
    UR for (int f = 0; f < 16; ++f) {
        simdgroup_matrix<T, 8, 8> am[KC];
        UR for (int kc = 0; kc < KC; ++kc) simdgroup_load(am[kc], v + f * 8 * CSV + kc * 8, CSV);
        UR for (int j = 0; j < NB; ++j) {
            // each frequency's product is summed over the channels in MA (half or float), the 16 of them in float
            simdgroup_matrix<MA, 8, 8> mf = simdgroup_matrix<MA, 8, 8>(MA(0));
            UR for (int kc = 0; kc < KC; ++kc) {
                simdgroup_matrix<T, 8, 8> bm;
                simdgroup_load(bm, u + (size_t(f) * C + kc * 8) * COP + j * 8, COP);
                simdgroup_multiply_accumulate(mf, am[kc], bm, mf);
            }
            UR for (int o = 0; o < 4; ++o) {
                const float c = AT[(o / 2) * 4 + f / 4] * AT[(o % 2) * 4 + f % 4];
                if (c != 0.0f)
                    UR for (int e = 0; e < 2; ++e) acc[o][j].thread_elements()[e] += c * float(mf.thread_elements()[e]);
            }
        }
    }
    short qid = lane / 4;
    short fm = (qid & 4) + ((lane / 2) % 4);
    short fn = (qid & 2) * 2 + (lane % 2) * 2;
    int tx = int(tile0) + fm;
    UR for (int o = 0; o < 4; ++o) {
        int Y = int(ry) + D * (2 * int(ty) + o / 2), X = int(rx) + D * (2 * tx + o % 2);
        if (Y >= H || X >= W || tx >= TXS) continue;
        size_t at = ((size_t(n) * H + Y) * W + X) * CO;
        UR for (int j = 0; j < NB; ++j) {
            int c = j * 8 + fn;
            if (c >= CO) continue;
            bool two = c + 1 < CO;
            float2 s = float2(acc[o][j].thread_elements()[0], acc[o][j].thread_elements()[1]) * float(SC);
            if (HASB) s += float2(float(b[c]), two ? float(b[c + 1]) : 0.0f);
            if (RES) s += two ? float2(*(const device vec<T, 2>*)(r + at + c)) : float2(float(r[at + c]), 0.0f);
            if (ACT == 1) s = max(s, 0.0f);
            else if (ACT == 2) s = select(s * float2(float(a[c]), two ? float(a[c + 1]) : 0.0f), s, s > 0.0f);
            if (CO % 2 == 0) *(device vec<T, 2>*)(out + at + c) = vec<T, 2>(s);
            else {
                out[at + c] = T(s.x);
                if (two) out[at + c + 1] = T(s.y);
            }
        }
    }
"""
_WINO: list[object] = []
_WINO_SGS = 2  # (1 above 32 input channels: the transformed tiles need 16 KB each)
_WINO_HALF_C = 32  # from this many input channels the per-frequency product is accumulated in half (CUDA's does too)


def wino_supported(cin: int, cout: int, k: tuple[int, int], stride: tuple[int, int], dtype: mx.Dtype) -> bool:
    """Whether `wino` takes this dense conv: 3x3 at stride 1, 16..32 input and 8..32 output channels (multiples of 8).

    Float16 or bfloat16 only. Measured (M1 Pro, 1 image): up to 3.6x faster than `mx.conv2d`; against MPS it wins at
    16 -> 16 and trails by a fifth at 32 -> 32.
    """
    return (
        k == (3, 3)
        and stride == (1, 1)
        and cin % 8 == 0
        and 16 <= cin <= 64
        and 1 <= cout <= 40
        and dtype in (mx.float16, mx.bfloat16)
    )


def wino(  # noqa: PLR0913
    x: mx.array,
    u: mx.array,
    bias: mx.array | None,
    dilation: int = 1,
    *,
    cout: int | None = None,
    act: int = 0,
    slope: mx.array | None = None,
    residual: mx.array | None = None,
) -> mx.array:
    """Same-padded 3x3 conv with `u = weights_padded(w, dtype)`, bias, `residual` (before the act) and `act` fused.

    `cout`: the real number of output channels when it is not a multiple of 8.
    """
    if not _WINO:
        _WINO.append(
            metal_kernel(
                name="conv_wino_fused",
                input_names=["x", "u", "b", "a", "r", "sz"],
                output_names=["out"],
                source=_WINO_SRC,
                header="#include <metal_simdgroup_matrix>\n" + _header(2),
            )
        )
    n, h, wd, c = x.shape
    cop = u.shape[2]
    co = cout or cop
    sgs = _WINO_SGS if c <= 32 else 1
    d = dilation
    tys, txs = (h + 2 * d - 1) // (2 * d), (wd + 2 * d - 1) // (2 * d)  # 2x2 tiles of a sub-image
    zero = mx.zeros((co,), dtype=x.dtype)
    return _WINO[0](  # ty: ignore[call-non-callable]
        inputs=[
            x,
            u,
            _wide(_as(bias, x.dtype) if bias is not None else zero),
            _wide(_as(slope, x.dtype) if slope is not None else zero),
            _wide(_as(residual, x.dtype) if residual is not None else zero),
            runtime_sizes(h, wd, tys, txs),
        ],
        template=[
            ("T", x.dtype), ("C", c), ("CO", co), ("COP", cop), ("D", d),
            ("SGS", sgs), ("SC", _scale(2, x.dtype)), ("MA", x.dtype if c >= _WINO_HALF_C else mx.float32),
            ("HASB", bias is not None), ("ACT", act),
            ("RES", residual is not None),
        ],
        grid=(-(-txs // (8 * sgs)) * sgs * 32, n * d * tys, d),
        threadgroup=(sgs * 32, 1, 1),
        output_shapes=[(n, h, wd, co)],
        output_dtypes=[x.dtype],
    )[0]  # fmt: skip


def weights_padded(w: mx.array, dtype: mx.Dtype) -> mx.array:
    """`weights(w, 2, dtype)` with the output channels zero-padded to a multiple of 8 (what `wino` multiplies)."""
    u = weights(w, 2, dtype)
    pad = -u.shape[2] % 8
    return mx.pad(u, [(0, 0), (0, 0), (0, pad)]) if pad else u
