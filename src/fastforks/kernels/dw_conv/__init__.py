"""Depthwise convolutions over channels-last fp16, the sums in fp32.

`dwconv`: any taps, stride and dilation, with the scale, shift and activation behind the conv; the usual square kernels
are unrolled, those of 9 x 9 and 15 x 15 taps (other than on GeForce also 5 x 5 and 7 x 7) read a tile of the inputs in
shared memory.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import torch

from fastforks._core.kernels import cubin_library, half_rate_fp32_acc
from fastforks.kernels._gemm import need_act, pixel_stride

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

_LAYOUTS = {
    (3, 1, 1): (1, 8), (3, 2, 2): (1, 4), (3, 2, 1): (1, 8), (3, 1, 2): (2, 2),
    (5, 1, 1): (2, 8), (5, 2, 2): (1, 4), (5, 2, 1): (1, 8), (7, 1, 1): (2, 8),
}  # fmt: skip
"""(taps, strides) of the unrolled square kernels: their output rows and columns per thread, SQUARE in dw_conv.cu."""
_SMALL = {(5, 1, 1): (150_000, (1, 2)), (7, 1, 1): (260_000, (1, 8))}
"""And those for maps of fewer outputs (N * C * P * Q) than the first entry (RTX 5060 Ti)."""
_MORE = {(3, 1, 1): (1, 8), (3, 2, 2): (1, 4), (5, 1, 1): (1, 2), (7, 1, 1): (1, 8)}
"""And those that take a residual or `_LEAKY`; the kernels for any taps take them too."""
_LEAKY = 11  # `conv_ops.SLOPE`
_TILED = (5, 7, 9, 15)
"""Taps of the kernels with a shared-memory tile. For 5 and 7 taps the unrolled ones win on a GeForce (RTX 5060 Ti: 5-13
% on large maps), the tiles elsewhere (at best by 9 and 27 % on an H100, 4 and 20 % on an A100, 19 % on an L4, 45 % on
Orin)."""
_DW = "ppppppp" + "i" * 16 + "ff"
STRUCTS = {"Dw": _DW}  # by-value kernel parameter structs (checked by tests/test_kernels.py)
SIGNATURES = (
    {
        f"dw_k{k}_s{sh}x{sw}_{r}x{c}": _DW
        for (k, sh, sw), (r, c) in (*_LAYOUTS.items(), *((key, layout) for key, (_, layout) in _SMALL.items()))
    }
    | {f"dw_k{k}_s{sh}x{sw}_{r}x{c}_more": _DW for (k, sh, sw), (r, c) in _MORE.items()}
    | {f"dw_tile{k}": _DW for k in _TILED}
    | dict.fromkeys(("dw_any", "dw_any_row4", "dw_any_row8", "dw_any_column"), _DW)
)
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


class _Plan(NamedTuple):
    """What a convolution of these sizes launches."""

    launch: Callable[..., None]
    shape: tuple[int, int, int, int]
    sizes: tuple[int, ...]
    threads: int


@functools.lru_cache(maxsize=4096)
def _plan(  # noqa: PLR0913, PLR0917 - a convolution's geometry
    x: tuple[int, ...],
    weight: tuple[int, ...],
    sh: int,
    sw: int,
    ph: int,
    pw: int,
    dh: int,
    dw: int,
    device: torch.device,
    more: bool,  # noqa: FBT001 - a keyword costs a cached call 0.06 us
    bottom: int | None = None,
    right: int | None = None,
) -> _Plan:
    """For a map and a weight of these shapes."""
    (n, c, h, w), (r, s, _) = x, weight
    bottom, right = ph if bottom is None else bottom, pw if right is None else right
    p, q = (h + ph + bottom - dh * (r - 1) - 1) // sh + 1, (w + pw + right - dw * (s - 1) - 1) // sw + 1
    if c % 4 or weight[2] != c or min(p, q) < 1:
        msg = f"dwconv needs C % 4 == 0 and a weight [R, S, C] that fits the map: {tuple(x)}, weight {tuple(weight)}"
        raise ValueError(msg)
    key, square = (r, sh, sw), r == s and dh == dw == 1
    threads = outputs = n * c * p * q
    grid = None
    below, small = _SMALL.get(key, (0, (0, 0)))
    few = torch.version.hip is not None and r == 5 and outputs < below  # noqa: PLR2004 - 672 x 14 x 14 on an RX 7900 XTX: 8.2 us, the tile 9.7
    if square and sh == sw == 1 and r in _TILED and (key not in _LAYOUTS or not (few or half_rate_fp32_acc(device))):
        name, grid = f"dw_tile{r}", (-(-c // 16), -(-q // 16), n * -(-p // 16))
    elif square and key in (_MORE if more else _LAYOUTS):
        rows, columns = _MORE[key] if more else small if outputs < below else _LAYOUTS[key]
        name, threads = f"dw_k{r}_s{sh}x{sw}_{rows}x{columns}", n * -(-p // rows) * -(-q // columns) * (c // 4)
        name += "_more" * more
    elif sh == 1 and (sw != 1 or r > s):
        name, threads = "dw_any_column", n * -(-p // (4 * dh)) * dh * q * (c // 4)
    elif sw == 1:
        name, wide = ("dw_any_row8", 8) if dw == 1 else ("dw_any_row4", 4)
        threads = n * p * -(-q // (wide * dw)) * dw * (c // 4)
    else:
        name, threads = "dw_any", n * p * q * (c // 4)
    launch = functools.partial(load(device).launch, name, grid or (-(-threads // 128), 1, 1), (128, 1, 1))
    return _Plan(launch, (n, c, p, q), (n, h, w, c, p, q, r, s, sh | sw << 16, dh | dw << 16, ph, pw), threads)


def _packed(t: torch.Tensor | None, shape: tuple[int, ...], dtype: torch.dtype) -> bool:
    return t is None or (t.dtype is dtype and t.shape == shape and t.is_contiguous() and not t.data_ptr() % 8)


def dwconv(  # noqa: PLR0913, PLR0917 - a convolution's arguments
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    stride: Sequence[int] = (1, 1),
    padding: Sequence[int] = (0, 0),
    act: int = 0,
    dilation: Sequence[int] = (1, 1),
    *,
    scale: torch.Tensor | None = None,
    shift: torch.Tensor | None = None,
    affine: tuple[float, float] = (1.0, 0.0),
    out: torch.Tensor | None = None,
    res: torch.Tensor | None = None,
) -> torch.Tensor:
    """`act((conv(x) + bias) * scale + shift (+ res)) * affine[0] + affine[1]`, rounded once.

    `x`: fp16 `[N, C, H, W]`, C a multiple of 4, best channels-last or a channel slice of such a map; `weight`
    `[R, S, C]` and `bias` `[C]`: fp16; `scale`, `shift`: fp32 `[C]`; `act`: a code of `_optimize/conv_ops.py`; `out`: a
    channels-last map or a channel slice of one to write to; `res`: a map like the output; `padding`: rows and columns,
    or (top, left, bottom, right).

    Raises:
        ValueError: The layout, dtype, sizes or activation are not supported.
    """
    if not 0 <= act < _LEAKY:
        need_act("dwconv", act, _LEAKY if affine[0] < 1 else _LEAKY - 1)  # a leaky relu needs its slope
    c, half = x.shape[1], torch.float16
    fits = x.dtype is half and _packed(weight, (*weight.shape[:2], c), half) and _packed(bias, (c,), half)
    if not (fits and _packed(scale, (c,), torch.float32) and _packed(shift, (c,), torch.float32)):
        shapes = f"x {tuple(x.shape)} {x.dtype}, weight {tuple(weight.shape)} {weight.dtype}"
        msg = f"dwconv needs fp16 maps, packed fp16 weights [R, S, C], bias [C] and fp32 scale, shift [C]: {shapes}"
        raise ValueError(msg)
    more = res is not None or act == _LEAKY
    launch, shape, sizes, threads = _plan(
        x.shape, weight.shape, *stride, *padding[:2], *dilation, x.device, more, *padding[2:]
    )
    ldx = c if x.is_contiguous(memory_format=torch.channels_last) else pixel_stride(x)
    if not ldx or ldx % 4 or x.data_ptr() % 8:
        x, ldx = x.clone(memory_format=torch.channels_last), c
    if out is None:
        y, ldy = torch.empty(shape, dtype=half, device=x.device, memory_format=torch.channels_last), c
    else:
        y, ldy = out, pixel_stride(out) if out.shape == shape and out.dtype is half else 0
        if not ldy or ldy % 4 or y.data_ptr() % 8:
            msg = (
                f"dwconv: out must be an 8-byte aligned channels-last fp16 map {shape}, got {tuple(y.shape)} {y.dtype}"
            )
            raise ValueError(msg)
    if res is not None:
        if ldy == c:
            res = res.contiguous(memory_format=torch.channels_last)
        fits = ldy == c or pixel_stride(res) == ldy  # `pixel_stride` of one pixel is not c
        if res.dtype is not half or res.shape != shape or not fits or res.data_ptr() % 8:
            msg = f"dwconv: the residual must be laid out as the output, fp16 {shape}: {tuple(res.shape)} {res.dtype}"
            raise ValueError(msg)
    if threads:
        launch(x, weight, bias, scale, shift, y, res, *sizes, ldx, ldy, act, threads, *affine)
    return y
