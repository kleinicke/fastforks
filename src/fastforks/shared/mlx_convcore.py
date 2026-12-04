"""The convolution dispatch of the MLX hand ports and the graph translator, without PyTorch.

Split out of `mlx_graph` (which imports torch): `_conv2d` (ragged channel counts padded to MLX's GEMM tiles, Winograd
chunking), the kernels-mode Winograd / direct convolution helpers, `conv1x1` and the module-level options the translator
(`GraphNet`) and the hand ports set around a call (`_KERNELS`, `_GEMM1X1`, `_HALF_WINO_F32`, `_HALF_WINO_PAD`, `_WINO`).
`mlx_graph` re-exports every name; its module attribute access forwards those options here.
"""

from __future__ import annotations

import functools
import operator
import os
from typing import TYPE_CHECKING, cast

from fastforks._core.mlx import ThreadDict, mx

if TYPE_CHECKING:
    from collections.abc import Sequence


# ---- reductions -------------------------------------------------------------------------------------------------
_KERNELS: bool = (
    False  # kernels mode: our Metal kernels (`fastforks.kernels.graph_mlx`) for depthwise convolution and pooling
)


# `GraphNet` option: half Winograd 3x3 convs run in float32
_HALF_WINO_F32: bool | str | tuple[tuple[int, int], ...] = False

# `_HALF_WINO_F32` value: every such conv, its two casts kept out of a compiled caller's fused kernels (`_unfused`)
UNFUSED_CASTS = "unfused-casts"


# `GraphNet` option: half-precision convs are padded into MLX's Winograd as float32 ones are
_HALF_WINO_PAD: bool | tuple[tuple[int, int], ...] = False


_GEMM1X1: bool = True  # `GraphNet` option: 1x1 convolutions as a GEMM (`conv1x1`)


# The depthwise kernel in portable mode too: `mx.conv2d(groups=C)` falls off its fast path at some channel counts
# (DAT's 180-channel 3x3 at 512^2: 75 ms against 2.6 ms, 72 per call, 5.7 of 16.4 s) and is never faster.
DW_KERNEL = not os.environ.get("FF_MLX_NO_DW_KERNEL")


WINO_TILE = int(os.environ.get("FF_WINO_M", "4"))  # Winograd output tile (2 or 4) of the kernels-mode 3x3 convolution


_WINO = ThreadDict()  # (id(weight), tile) -> (weight, its Winograd-domain form), per GraphNet


WINO_LAZY_MB = float(os.environ.get("FF_WINO_LAZY_MB", "4"))  # transformed weights above this size are made per call


WINO_SMALL_HW = 16 * 16  # a map of at most this many pixels uses F(2,3): its weights are 1.8x (not 4x) the 3x3 kernel


def _wino_ok(
    xl: mx.array, w: mx.array, stride: Sequence[int], padding: Sequence[int], dilation: Sequence[int], groups: int
) -> bool:
    """Whether the kernels-mode Winograd path takes this (NHWC input) convolution: dense 3x3, stride 1, pad 1."""
    if groups != 1 or tuple(w.shape[2:]) != (3, 3) or tuple(stride) != (1, 1) or tuple(padding) != (1, 1):
        return False
    if tuple(dilation) != (1, 1) or xl.shape[3] != w.shape[1] or w.shape[0] > 1024 or w.shape[1] > 1024:
        return False
    from fastforks.kernels.conv_mlx import ops as conv_ops

    return conv_ops.supported(tuple(xl.shape), w.shape[0])


def _pair(v: Sequence[int]) -> tuple[int, int]:
    return cast("tuple[int, int]", tuple(v))


def _direct_ok(cin: int, hw: int, wshape: Sequence[int], stride: Sequence[int]) -> bool:
    """Whether the kernels-mode direct few-channel conv takes this dense 2-D conv (`hw` input pixels, OIHW `wshape`)."""
    if len(wshape) != 4 or cin != wshape[1] or hw < DIRECT_MIN_HW or DIRECT_OFF:
        return False
    from fastforks.kernels.conv_mlx import ops as conv_ops

    return conv_ops.direct_supported(wshape[1], wshape[0], _pair(wshape[2:]), _pair(stride))


DIRECT_MIN_HW = 128 * 128  # smaller maps: launch-bound either way, `mx.conv2d` keeps them


DIRECT_OFF = bool(os.environ.get("FF_MLX_NO_DIRECT"))  # kernels mode without the direct few-channel conv


def _wino3d_ok(
    xl: mx.array, w: mx.array, stride: Sequence[int], padding: Sequence[int], dilation: Sequence[int], groups: int
) -> bool:
    """Whether the kernels-mode 3x3x3 Winograd path takes this (NDHWC input) convolution: dense, stride 1, pad 1."""
    if not _KERNELS or groups != 1 or tuple(w.shape[2:]) != (3, 3, 3) or tuple(stride) != (1, 1, 1):
        return False
    if tuple(padding) != (1, 1, 1) or tuple(dilation) != (1, 1, 1) or xl.shape[4] != w.shape[1]:
        return False
    from fastforks.kernels.conv_mlx import ops as conv_ops

    return conv_ops.supported3d(tuple(xl.shape), w.shape[0], xl.dtype.size)


def _wino3d_weights(w: mx.array, dtype: mx.Dtype) -> mx.array:
    """The stacked-tap Winograd weights of the constant 3x3x3 kernel `w` (cached like `_wino_weights`)."""
    hit = _WINO.get((-id(w), 4))
    if hit is None:
        from fastforks.kernels.conv_mlx import ops as conv_ops

        hit = _WINO[-id(w), 4] = (w, conv_ops.weights3d(mx.transpose(w, (0, 2, 3, 4, 1)), 4, dtype))
    return hit[1]


def _wino_tile(xl: mx.array) -> int:
    """The Winograd tile of this NHWC input.

    F(2,3) on tiny maps (16x16 with 512 channels: 0.20 ms against 0.36 for F(4,3), and 8 MB of weights per layer,
    not 18), else `WINO_TILE`.
    """
    return 2 if xl.shape[1] * xl.shape[2] <= WINO_SMALL_HW else WINO_TILE


def _wino_weights(w: mx.array, wl: mx.array, dtype: mx.Dtype, m: int) -> mx.array:
    """The tile-`m` Winograd-domain weights of constant `w`, made on first use (also while tracing a segment)."""
    hit = _WINO.get((id(w), m))
    if hit is None:
        from fastforks.kernels.conv_mlx import ops as conv_ops

        if (m + 2) ** 2 * w.shape[0] * w.shape[1] * dtype.size > WINO_LAZY_MB * (1 << 20):
            # a big layer's transformed weights are not held (4x the kernel for F(4,3)): one layer's transient per call
            return conv_ops.weights_graph(wl, m, dtype)
        hit = _WINO[id(w), m] = (w, conv_ops.weights(wl, m, dtype))  # `w` stays referenced so its id is not reused
    return hit[1]


ALIGN_OFF = bool(os.environ.get("FF_MLX_NO_ALIGN"))  # `mx.conv2d` with ragged channel counts as they are


WIDE_OUT_OFF = bool(os.environ.get("FF_MLX_NO_WIDE_OUT"))  # 32 / 48-output 3x3 convs on MLX's narrow tile


SPLIT_IN_OFF = bool(os.environ.get("FF_MLX_NO_SPLIT_IN"))  # very wide-input 3x3 convs as one `mx.conv2d`


OUT64_OFF = bool(os.environ.get("FF_MLX_NO_OUT64"))  # output counts as they are, not padded to a multiple of 64


WINO_CHUNK_BYTES = int(os.environ.get("FF_MLX_WINO_CHUNK_MB", "128")) << 20  # see `_conv2d`


WINO32_OFF = bool(os.environ.get("FF_MLX_NO_WINO32"))  # float32 odd multiples of 16 not padded into MLX's Winograd


WINO64_OFF = bool(os.environ.get("FF_MLX_NO_WINO64"))  # ... nor narrow multiples of 16 up to the next multiple of 64


WINO_PAD_SAMPLE_BYTES = int(os.environ.get("FF_MLX_WINO_PAD_MB", "512")) << 20  # see `_conv2d`


MM1X1_OFF = bool(os.environ.get("FF_MLX_NO_MM1X1"))  # 1x1 convolutions through `mx.conv2d`, not as a GEMM


MM1X1_ALL = bool(os.environ.get("FF_MLX_MM1X1_ALL"))  # ... or every one of them as a GEMM, whatever its widths


MM1X1_NO_ADDMM = bool(os.environ.get("FF_MLX_MM1X1_NO_ADDMM"))  # the GEMM's bias as a separate add, not fused


MM1X1_MAX_WEIGHT = 1 << 20  # a weight of this many elements or more stays a convolution (`conv1x1_ok`: peak memory)


MM1X1_MID_HW = 128 * 128  # 17-32 outputs: a GEMM only from this many positions and 64 inputs on (`conv1x1_ok`)


def conv1x1_ok(
    cin: int,
    cout: int,
    positions: int,
    kernel: Sequence[int],
    stride: Sequence[int],
    padding: Sequence[int],
    groups: int,
) -> bool:
    """Whether a dense 2-D convolution is faster as `conv1x1`'s GEMM: 1x1, stride 1, unpadded, enough outputs.

    `positions` is `N * H * W` (0 when a hand-written port does not know it while building). M1 Pro, MLX 0.32.4,
    bias included, GEMM time / `mx.conv2d` time (through `_conv2d`'s channel padding), float16 and float32 alike:

    - 33 outputs and more: 0.4-0.9 at every input width and map size from 32x32 on (512x512: 96 -> 288 0.63 / 0.52,
      256 -> 256 0.69 / 0.57, 180 -> 180 0.51 / 0.49, 24 -> 96 0.39 / 0.30; 64x64: 256 -> 256 0.84 / 0.81);
      launch-bound and equal below.
    - 2-16 outputs: `mx.conv2d` has a narrow-output path there, 1.1-2.2x faster than the GEMM from 16 inputs on
      (256x256 256 -> 8: 1.70 / 1.37), so these stay.
    - 17-32 outputs (which `_conv2d` pads to 32): 0.46-0.93 from 64 inputs and 128x128 on; 0.9-1.1 on smaller maps
      or narrower inputs (48 -> 32 at 512x512: 1.08), so only the first.
    - 1 output (a matrix-vector product): 0.4-0.95.

    Stride 2 is as fast either way (the conv reads a quarter of the positions), so it stays a conv. So does a
    weight of `MM1X1_MAX_WEIGHT` elements or more: RegNetY-160's 1232 -> 1232 layers at 14x14 are 25% faster as
    GEMMs (the net 18.4 -> 16.3 ms) but leave 40 MB more in MLX's buffer cache (peak footprint 1060 -> 1104 MB),
    with the fused bias or without, from a contiguous matrix or a transposed view; 448 wide there is no difference.
    The fused bias is not less accurate than the convolution's (float16 against float32, 256 -> 256: relative
    error 1.8e-4 against 2.0-2.5e-4) and 9-13% of a Restormer or NAFNet (`FF_MLX_MM1X1_NO_ADDMM`).
    """
    if MM1X1_OFF or groups != 1 or tuple(kernel) != (1, 1) or tuple(stride) != (1, 1) or any(padding):
        return False
    if MM1X1_ALL:
        return True
    if cin * cout >= MM1X1_MAX_WEIGHT:
        return False
    return cout > 32 or cout == 1 or (cout > 16 and cin >= 64 and positions >= MM1X1_MID_HW)


def _mm1x1_ok(
    xl: mx.array, w: mx.array, b: mx.array | None, stride: Sequence[int], padding: Sequence[int], groups: int
) -> bool:
    """Whether `conv1x1` takes this convolution of the translator (NHWC input, OIHW weights)."""
    positions = xl.shape[0] * xl.shape[1] * xl.shape[2]
    return (
        _GEMM1X1
        and conv1x1_ok(xl.shape[3], w.shape[0], positions, w.shape[2:], stride, padding, groups)
        and xl.dtype == w.dtype
        and w.dtype in (mx.float16, mx.bfloat16, mx.float32)
        and (b is None or b.ndim == 1)
    )


def conv1x1(xl: mx.array, wm: mx.array, b: mx.array | None) -> mx.array:
    """A 1x1 stride-1 convolution of NHWC `xl` as one GEMM over its `[N * H * W, C]` view; `wm` is `[in, out]`.

    The bias is fused (`mx.addmm`) when it has the data's dtype.
    """
    n, h, wd, cin = xl.shape
    x2 = xl.reshape(-1, cin)
    if b is None:
        y = x2 @ wm
    elif b.dtype == xl.dtype == wm.dtype and not MM1X1_NO_ADDMM:
        y = mx.addmm(b, x2, wm)
    else:
        y = x2 @ wm + b
    return y.reshape(n, h, wd, wm.shape[1])


def _mlx_winograd(
    wshape: Sequence[int],
    cout: int,
    stride: tuple[int, ...],
    dilation: tuple[int, ...],
    groups: int,
    positions: int,
) -> bool:
    """Whether `mx.conv2d` runs an OHWI kernel of this shape with `cout` outputs as Winograd.

    MLX 0.32's dispatch: dense 3x3, stride and dilation 1, channels multiples of 32 summing to at least 256, at least
    4096 positions (checked against the float16 error, which jumps 17x exactly there).
    """
    cin = wshape[3]
    return (
        groups == 1
        and tuple(wshape[1:3]) == (3, 3)
        and stride == (1, 1)
        and dilation == (1, 1)
        and cin % 32 == 0
        and cout % 32 == 0
        and cin + cout >= 256
        and positions >= 4096
    )


def _wino_bytes(positions: int, cin: int, cout: int, dtype: mx.Dtype) -> int:
    """About the bytes of MLX's Winograd transforms (input and output tiles) for one sample of `positions` pixels."""
    return 4 * positions * (cin + cout) * dtype.size


def _unfused(x: mx.array) -> mx.array:
    """`x` itself (no copy) behind a primitive `mx.compile` does not fuse across (`stop_gradient` is fused through)."""
    return mx.depends(x, x)


def _conv2d(
    xl: mx.array,
    wl: mx.array,
    stride: tuple[int, ...],
    padding: tuple[int, ...],
    dilation: tuple[int, ...],
    groups: int,
) -> mx.array:
    """`mx.conv2d` with ragged channel counts padded to the widths its GEMM tiles take (zero weights, output sliced).

    MLX's implicit GEMM is much slower on output channels that are not a multiple of 16 and on wide inputs that are not
    a multiple of 32 (M1 Pro, float16, 256x376: 128 -> 126 3x3 11.3 -> 5.0 ms padded to 128; 1x1 1.7 -> 1.2 ms;
    130 -> 128 9.3 -> 6.4 ms with the input padded to 160; 258 -> 128 17.3 -> 10.1 ms). RAFT-style motion encoders
    (`128 - 2`), GRU inputs (`128 + 2 + ...`) and correlation features hit both. The padded-input gains are MLX
    switching to Winograd, so half precision outside kernels mode does not pad into it (see below).
    """
    cout, cin = wl.shape[0], wl.shape[3]
    if (
        _HALF_WINO_F32
        and (not isinstance(_HALF_WINO_F32, tuple) or (cin, cout) in _HALF_WINO_F32)
        and not _KERNELS
        and xl.dtype in (mx.float16, mx.bfloat16)
        and _mlx_winograd(wl.shape, cout, stride, dilation, groups, xl.shape[0] * xl.shape[1] * xl.shape[2])
    ):
        # MLX's half Winograd (relative mean 6e-3 against the direct conv's 3.5e-4) is too coarse for some nets
        if _HALF_WINO_F32 != UNFUSED_CASTS:
            f32 = _conv2d(xl.astype(mx.float32), wl.astype(mx.float32), stride, padding, dilation, groups)
            return f32.astype(xl.dtype)
        # Fused into the caller's chains, the casts make the maps that reach MLX's Winograd build other kernels than
        # smaller maps (about 0.2 s each at the first such size in a process). Not free for every net: opt-in.
        f32 = _conv2d(_unfused(xl).astype(mx.float32), wl.astype(mx.float32), stride, padding, dilation, groups)
        return _unfused(f32.astype(xl.dtype))
    if ALIGN_OFF:
        return mx.conv2d(xl, wl, stride=stride, padding=padding, dilation=dilation, groups=groups)
    if (
        not SPLIT_IN_OFF
        and groups == 1
        and wl.shape[1] * wl.shape[2] > 1
        and stride == (1, 1)
        and dilation == (1, 1)
        and xl.shape[1] * xl.shape[2] <= 48 * 48
        and (cin >= 1920 or (cin >= 1280 and xl.dtype == mx.float32 and xl.shape[1] * xl.shape[2] <= 24 * 24))
    ):
        # MLX's implicit GEMM slows down on very wide inputs at small spatial sizes (a UNet's concatenated skips);
        # input slices of 640 summed are faster (M1 Pro 3x3, 24^2 2560 -> 1280: float16 26.5 -> 12.2 ms, float32
        # 60.4 -> 14.5 ms; 12^2: 6.9 -> 3.8 / 15.5 -> 5.6 ms; float32 24^2 1280 -> 1280 12.7 -> 7.4 ms)
        parts = [
            _conv2d(xl[..., s : s + 640], wl[..., s : s + 640], stride, padding, dilation, groups)
            for s in range(0, cin, 640)
        ]
        return functools.reduce(operator.add, parts)
    pad_out = (-cout) % 16 if groups == 1 and cout >= 16 else 0
    spatial = wl.shape[1] * wl.shape[2] > 1
    pad_in = (-cin) % 32 if groups == 1 and cin >= 64 and stride == (1, 1) and spatial else 0
    wino_pad = _KERNELS or _HALF_WINO_PAD is True or (_HALF_WINO_PAD and (cin, cout) in _HALF_WINO_PAD)
    half = not wino_pad and xl.dtype in (mx.float16, mx.bfloat16)  # half precision that stays out of MLX's Winograd
    o = cout + pad_out
    per_sample = xl.shape[1] * xl.shape[2]
    if (
        pad_in
        and _mlx_winograd((o, *wl.shape[1:3], cin + pad_in), o, stride, dilation, groups, xl.shape[0] * per_sample)
        and _wino_bytes(per_sample, cin + pad_in, o, xl.dtype) > WINO_PAD_SAMPLE_BYTES
    ):
        # not padded into a big Winograd: no faster there, and a transient that the batch chunks below do not bound
        # (2 x 312x420 196 -> 128 float32: 54.8 ms / 336 MB as it is, 57.5 ms / 987 MB padded to 224 inputs)
        pad_in = 0
    if (
        not WIDE_OUT_OFF
        and groups == 1
        and spatial
        and stride == (1, 1)
        and dilation == (1, 1)
        and (o == 48 or (o == 32 and (cin >= 128 or (cin >= 64 and xl.dtype == mx.float32))))
    ):
        # a 3x3 with 32-48 outputs takes MLX's narrow tile, slower than the 64-wide one (512^2, 160 -> 32:
        # float16 16.5 -> 13.2 ms, float32 27.8 -> 15.6 ms; 64 -> 32 float32 11.2 -> 6.8 ms; 160 -> 48 float32
        # 21.5 -> 15.8 ms; at 32 -> 32 and float16 64 -> 32 the narrow one is as fast or faster): zero outputs to 64
        pad_out = 64 - cout
    o64 = -(-o // 64) * 64
    if (
        not OUT64_OFF
        and groups == 1
        and dilation == (1, 1)
        and o > 64
        and o % 64
        and (spatial or (xl.dtype == mx.float32 and stride == (1, 1)))
        and (stride != (1, 1) or o % 64 != 32 or o == 96 or not spatial)
    ):
        # MLX's conv GEMM is slow on output counts that are not a multiple of 64 (M1 Pro, 8 x 96x128 3x3, float32:
        # 128 -> 96 41 -> 7 ms padded to 128, 96 -> 144 67 -> 6.4, 256 -> 112 83 -> 10.5, stride 2 64 -> 96 2.8 -> 1.4;
        # float16 alike; 1x1 float32 256 -> 208 19.5 -> 4.8). At stride 1, 160 / 224 / 288 outputs are as fast unpadded.
        # Not into or within MLX's Winograd (a Winograd conv is slower padded): the output stays bit-identical (the
        # zero columns are sliced off).
        hw = xl.shape[0] * xl.shape[1] * xl.shape[2]
        cin_p = cin + pad_in
        if not any(_mlx_winograd((c, *wl.shape[1:3], cin_p), c, stride, dilation, groups, hw) for c in (o, o64)):
            pad_out = o64 - cout
        elif (
            not WINO32_OFF
            and not half
            and o % 32 == 16
            and _mlx_winograd((o + 16, *wl.shape[1:3], cin_p), o + 16, stride, dilation, groups, hw)
        ):
            # an odd multiple of 16 (MLX's implicit GEMM is erratic there, 2-8x off): 16 more outputs put the conv
            # into MLX's Winograd, always faster in the shapes measured (M1 Pro 3x3, float32: mvsplat's 8 x 160x256
            # 192 -> 176 275 -> 70 ms, 8 x 96x128 256 -> 112 17.9 -> 9.9; float16
            # 192 -> 176 107 -> 34 ms). Float32 (error ~4e-6) and kernels mode only: portable half precision stays
            # out of MLX's Winograd (below). Not for multiples of 32 (256 -> 96 into 128 was slower). Not when one
            # sample's Winograd transforms exceed `WINO_PAD_SAMPLE_BYTES`: the transient (about 6 x the input) is not
            # bounded by the batch chunks below (MLX frees a chunk's buffers only once its command buffer completes),
            # and there the direct conv is only 10-30 % slower (LoFTR's 2 x 312x420 224 -> 208: 70 -> 101 ms, but
            # +1290 MB; 256x376 256 -> 208 33 -> 37 ms, +436 MB)
            if _wino_bytes(per_sample, cin_p, o + 16, xl.dtype) <= WINO_PAD_SAMPLE_BYTES:
                pad_out = o + 16 - cout
            elif pad_in and not _mlx_winograd((o64, *wl.shape[1:3], cin), o64, stride, dilation, groups, hw):
                # too big for Winograd: a multiple of 64 outputs on the unpadded (so not Winograd) input instead, the
                # GEMM's fast tile (2 x 312x420 196 -> 196: 208 outputs on 224 inputs 101-163 ms, 256 on 196 97 ms)
                pad_out, pad_in = o64 - cout, 0
        elif (
            not WINO64_OFF
            and not half
            and not _KERNELS
            and not _mlx_winograd((o, *wl.shape[1:3], cin_p), o, stride, dilation, groups, hw)
            and _wino_bytes(per_sample, cin_p, o64, xl.dtype) <= WINO_PAD_SAMPLE_BYTES
        ):
            # too narrow for MLX's Winograd (inputs + outputs under 256) but in it at the next multiple of 64, and no
            # odd multiple of 16 to round up above: the GEMM is erratic here too (M1 Pro 3x3, float32, 135x240:
            # 128 -> 80 3.3 -> 2.2 ms, 128 -> 96 5.4 -> 2.2, 64 -> 144 7.3 -> 1.9; 8 x 96x128 128 -> 80 63 -> 6.0,
            # 128 -> 96 9.5 -> 6.0; 64x64 0.7 -> 0.55; igev-plusplus-sceneflow's 128 GRU convs 128 -> 96 on 256x376:
            # 15.7 -> 11.5 s at the same peak). Same precision rule and transient bound as
            # above (270x480 128 -> 96: 21.5 -> 7.7 ms but 159 -> 776 MB, so not padded there). Not in kernels mode:
            # no gain there (igev-plusplus-sceneflow float32 10.35 -> 10.33 s, float16 5.38 -> 5.58 s).
            pad_out = o64 - cout
    if (pad_out or pad_in) and half:
        # Half precision: padding must not move the conv into MLX's Winograd, whose float16 error is ~17x the direct
        # conv's (relative mean 6e-3 against 3.5e-4, bfloat16 4.8e-2; float32 4e-6). Its speed-up was all the input
        # padding gave: without Winograd a padded input is no faster or much slower (512^2, 144 -> 160 inputs: 4x).
        # HAT's 180-channel convs padded to 192 put hat-x4 float16 over its golden (mean 0.00058 -> 0.00092).
        # Kernels mode runs its own Winograd (F(4,3), 2.9e-3) anyway and keeps the padding; so does a net that opts in
        # (`half_wino_pad`: LoFTR's 196-channel FPN convs, 2 x 192x256 196 -> 196 26 -> 12 ms, 256 -> 196 33 -> 13 ms).
        pad_in = 0
        hw = xl.shape[0] * xl.shape[1] * xl.shape[2]
        if _mlx_winograd(wl.shape, cout + pad_out, stride, dilation, groups, hw) and not _mlx_winograd(
            wl.shape, cout, stride, dilation, groups, hw
        ):
            pad_out = 0
    if pad_out or pad_in:
        wl = mx.pad(wl, [(0, pad_out), (0, 0), (0, 0), (0, pad_in)])
    if pad_in:
        xl = mx.pad(xl, [(0, 0), (0, 0), (0, 0), (0, pad_in)])
    n, hw = xl.shape[0], xl.shape[1] * xl.shape[2]
    if n > 1 and _mlx_winograd(wl.shape, wl.shape[0], stride, dilation, groups, n * hw):
        # MLX's Winograd holds the transformed input and product of the whole batch (about 4 x the input plus output
        # per sample): above `WINO_CHUNK_BYTES` the samples run one chunk after the other (`mx.depends`), the same
        # result with a bounded transient (mvsplat's 8 x 160x256 192 -> 192, float32: peak 3902 -> 3054 MB, faster)
        per = 4 * hw * (wl.shape[3] + wl.shape[0]) * xl.dtype.size
        step = max(1, WINO_CHUNK_BYTES // per)
        if step < n and n * per > 2 * WINO_CHUNK_BYTES:
            outs: list[mx.array] = []
            for i in range(0, n, step):
                xi = xl[i : i + step]
                if outs:
                    xi = mx.depends(xi, outs[-1])
                outs.append(mx.conv2d(xi, wl, stride=stride, padding=padding, dilation=dilation, groups=groups))
            y = mx.concatenate(outs, axis=0)
            return y[..., :cout] if pad_out else y
    y = mx.conv2d(xl, wl, stride=stride, padding=padding, dilation=dilation, groups=groups)
    return y[..., :cout] if pad_out else y


def _edge_pad(x: mx.array, pad: Sequence[int], *, reflect: bool, last: int = 0) -> mx.array:
    """Reflection / replication padding of the trailing dims (`pad` in `F.pad` order) by slices and concatenations.

    `last`: trailing axes that come after the padded ones (1: `x` is a channels-last view).
    """
    for i in range(len(pad) // 2):
        ax, lo, hi = x.ndim - 1 - last - i, pad[2 * i], pad[2 * i + 1]
        n = x.shape[ax]
        parts = []
        if lo > 0:
            idx = [slice(None)] * x.ndim
            idx[ax] = slice(lo, 0, -1) if reflect else slice(0, 1)
            part = x[tuple(idx)]
            parts.append(part if reflect else mx.repeat(part, lo, axis=ax))
        parts.append(x)
        if hi > 0:
            idx = [slice(None)] * x.ndim
            idx[ax] = slice(n - 2, (n - 2 - hi) if n - 2 - hi >= 0 else None, -1) if reflect else slice(n - 1, n)
            part = x[tuple(idx)]
            parts.append(part if reflect else mx.repeat(part, hi, axis=ax))
        x = mx.concatenate(parts, axis=ax) if len(parts) > 1 else x
    return x
