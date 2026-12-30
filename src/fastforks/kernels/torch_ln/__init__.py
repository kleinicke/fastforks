"""LayerNorm and RMSNorm over the last dim: one read and one write of the fp16 or fp32 map, fp32 statistics.

PyTorch's kernel gives every row a 128-thread block and reads it twice: 270 us for `[76800, 64]` fp16 on an RTX 5060 Ti
and 37 us for `[5184, 1024]`, where a copy takes 10 and 11 us and this one 11 and 12. During a `kernels` call
`layer_norm` and `rms_norm` stand in for `torch.nn.functional`'s (`_core.torch_ops`), so no network names them. The
others fuse a neighbour into the pass: the residual add (`add_layer_norm`), Swin's / Hiera's window layout
(`layer_norm_windows`), zero columns for an aligned GEMM (`padded_layer_norm`). `response_scale` is half of ConvNeXt
V2's response norm.
"""

from __future__ import annotations

from functools import cache, lru_cache, partial
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.kernels import compute_capability, cubin_library
from fastforks._core.patch import is_base, override

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

# (lanes a row, vectors a lane), the first that holds the row: full warps, and as few vectors as the reads allow
SHAPES = ((8, 1), (8, 2), (8, 3), (32, 1), (16, 3), (32, 2), (32, 3), (32, 4), (32, 5), (32, 6), (32, 8), (32, 16))
_THREADS = 128  # fixed: 4 warps a block spread short maps over the SMs
_ARGS = "ppppppliifi"
SIGNATURES = {
    f"ln_{kind}{width}_k{k}_g{g}": _ARGS + ("iiii" if kind[1:] else "")
    for kind in ("h", "f", "add_", "to_")
    for width in (4, 8)
    for g, k in SHAPES
} | {f"ln_full8_k{k}_g{g}": _ARGS for g, k in SHAPES}
SIGNATURES |= {"grn_squares": "ppli", "grn_scale": "pppiif"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
MAX_CHANNELS = 4096  # 2048 where C is not a multiple of 8
_LAYER, _BIAS_FREE, _RMS = range(3)
Norm = tuple[torch.Tensor, torch.Tensor, float]  # weight, bias, eps


@cache
def _quick_rows(device: torch.device) -> int:
    return 1024 if compute_capability(device) == (12, 0) else 0


def _short(x: torch.Tensor) -> bool:
    """Whether PyTorch's kernel takes at most the few microseconds that its launch is faster than ours."""
    n = x.numel()
    return n <= 384 * 1024 and n <= _quick_rows(x.device) * x.shape[-1]


def _step(x: torch.Tensor) -> int:
    """The bytes of one of the kernel's vectors, which its pointers are aligned to."""
    return 8 if x.shape[-1] % 8 and x.dtype is torch.float16 else 16


def _fits(x: torch.Tensor, *affine: torch.Tensor | None) -> bool:
    dtype, c = x.dtype, x.shape[-1] if x.ndim else 1
    if c % 4 or not (x.is_cuda and x.numel()) or c > (MAX_CHANNELS // 2 if c % 8 else MAX_CHANNELS):
        return False
    if dtype is not torch.float16 and dtype is not torch.float32:
        return False
    for t in affine:
        if t is not None and (
            t.dtype is not dtype or t.shape != (c,) or not t.is_contiguous() or t.data_ptr() % _step(x)
        ):
            return False
    return True


@lru_cache(maxsize=4096)
def _launcher(kind: str, c: int, width: int, rows: int, device: torch.device) -> Callable[..., None]:
    """The launch of kernel `kind` over `rows` rows of `c` channels, written as `width`."""
    values = 4 if c % 8 else 8
    lanes, steps = next((g, k) for g, k in SHAPES if g * k * values >= max(c, width))
    if kind == "h" and lanes * steps * values == c and not width:
        kind = "full"
    grid = -(-rows * lanes // _THREADS), 1, 1
    return partial(load(device).launch, f"ln_{kind}{values}_k{steps}_g{lanes}", grid, (_THREADS, 1, 1))


def _run(  # noqa: PLR0913 - the kernel's arguments
    kind: str,
    tensors: Sequence[torch.Tensor | None],
    eps: float,
    mode: int = _LAYER,
    *,
    width: int = 0,
    rows: int = 0,
    window: tuple[int, ...] = (),
) -> None:
    """Launch over `rows` rows (default: x's); `tensors`: x, residual, weight, bias, sum, output."""
    x = tensors[0]
    assert x is not None  # noqa: S101
    c = x.shape[-1]
    rows = rows or x.numel() // c
    _launcher(kind, c, width, rows, x.device)(*tensors, rows, c, width or c, eps, mode, *window)


def _norm(
    x: torch.Tensor, weight: torch.Tensor | None, bias: torch.Tensor | None, eps: float, mode: int = _LAYER
) -> torch.Tensor | None:
    """The norm of `x`, or None if the kernel does not take it."""
    if not _fits(x, weight, bias):
        return None
    x = x.contiguous()
    if x.data_ptr() % _step(x):
        return None
    y = torch.empty_like(x)
    _run("h" if x.dtype is torch.float16 else "f", (x, None, weight, bias, None, y), eps, mode)
    return y


def _ours(x: torch.Tensor, *, every: bool) -> bool:
    """Whether a `torch.nn.functional` call is a model's (inference mode) and, unless `every`, pays for its launch."""
    return x.is_cuda and (every or not _short(x)) and torch.is_inference_mode_enabled()


def layer_norm(  # noqa: PLR0913 - PyTorch's signature
    input: torch.Tensor,  # noqa: A002 - torch's name
    normalized_shape: Sequence[int],
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    eps: float = 1e-5,
    *,
    every: bool = False,
) -> torch.Tensor:
    """`torch.nn.functional.layer_norm`."""
    if len(normalized_shape) == 1 and _ours(input, every=every):
        if torch.is_autocast_enabled("cuda"):  # its rule: in float32
            input = input.float()  # noqa: A001
            weight, bias = (None if t is None else t.float() for t in (weight, bias))
        if (y := _norm(input, weight, bias, eps)) is not None:
            return y
    return torch.layer_norm(input, normalized_shape, weight, bias, eps, torch.backends.cudnn.enabled)


def rms_norm(
    input: torch.Tensor,  # noqa: A002 - torch's name
    normalized_shape: Sequence[int],
    weight: torch.Tensor | None = None,
    eps: float | None = None,
    *,
    every: bool = False,
) -> torch.Tensor:
    """`torch.nn.functional.rms_norm`."""
    half_cast = input.dtype is torch.float16 and torch.is_autocast_enabled("cuda")
    if len(normalized_shape) == 1 and eps is not None and not half_cast and _ours(input, every=every):
        y = _norm(input, weight, None, eps, _RMS)
        if y is not None:
            return y
    return torch.rms_norm(input, normalized_shape, weight, eps)


def padded_layer_norm(x: torch.Tensor, norm: Norm, width: int) -> torch.Tensor:
    """`F.pad(layer_norm(x), (0, width - C))`: rows a GEMM or convolution can read as whole vectors."""
    weight, bias, eps = norm
    if _fits(x, weight, bias) and x.is_contiguous() and x.data_ptr() % _step(x) == 0:
        y = x.new_empty((*x.shape[:-1], width))
        _run("h" if x.dtype is torch.float16 else "f", (x, None, weight, bias, None, y), eps, width=width)
        return y
    return F.pad(layer_norm(x, x.shape[-1:], weight, bias, eps), (0, width - x.shape[-1]))


def windows_shape(x: torch.Tensor, ws: int) -> tuple[int, int, int, int]:
    """`window_partition`'s output shape for a `[B, H, W, C]` map (zero padding to multiples of `ws`)."""
    b, h, w, c = x.shape
    return b * -(-h // ws) * -(-w // ws), ws, ws, c


def fits_windows(x: torch.Tensor, norm: Norm) -> bool:
    """Whether `add_layer_norm` and `layer_norm_windows` take the map `x`: aligned contiguous fp16 rows."""
    aligned = x.dtype is torch.float16 and x.is_contiguous() and not x.data_ptr() % _step(x)
    return aligned and _fits(x, *norm[:2])


def _check(x: torch.Tensor, norm: Norm, shift: int, window: int) -> None:
    if x.ndim != 4 or not fits_windows(x, norm):  # noqa: PLR2004 - [B, H, W, C]
        msg = "torch_ln: expected aligned contiguous CUDA fp16 [B, H, W, C] maps and fp16 [C] affine parameters"
        raise ValueError(msg)
    if shift and not 0 < shift < window:
        msg = f"torch_ln: shift {shift} needs 0 < shift < window ({window})"
        raise ValueError(msg)


def add_layer_norm(
    x: torch.Tensor, r: torch.Tensor, norm: Norm, *, window: int = 0, shift: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """`s = x + r` and `layer_norm(s)` in one pass; both fp16 `[B, H, W, C]` like `x`.

    `window` > 0: `r` is window-ordered, `[B * windows, window, window, C]` of the zero-padded map, as the attention
    output of a windowed block: `s = x + window_unpartition(r, window, pad_hw, (H, W))`. `shift` > 0: of the map rolled
    by (-shift, -shift), so `s = x + roll(window_unpartition(r), (shift, shift))` cropped to `[H, W]`.
    """
    _check(x, norm, shift, window)
    expected = windows_shape(x, window) if window else x.shape
    if r.shape != expected or r.dtype is not x.dtype or not r.is_contiguous() or r.data_ptr() % 16:
        msg = f"add_layer_norm: residual {r.dtype} {tuple(r.shape)}, expected aligned contiguous fp16 {tuple(expected)}"
        raise ValueError(msg)
    s, y = torch.empty_like(x), torch.empty_like(x)
    if x.numel():
        rows = x.numel() // x.shape[-1]
        layout = (*x.shape[1:3], window, shift) if window else (1, rows, rows, 0)  # one window of one row
        _run("add_", (x, r, *norm[:2], s, y), norm[2], window=layout)
    return s, y


def layer_norm_windows(x: torch.Tensor, norm: Norm, window: int, *, shift: int = 0) -> torch.Tensor:
    """`window_partition(layer_norm(x), window)`: `[B * windows, window, window, C]` with zero padding tokens.

    `shift` > 0: the windows of the padded map rolled by (-shift, -shift), as Swin's shifted blocks.
    """
    _check(x, norm, shift, window)
    y = x.new_empty(windows_shape(x, window))
    if x.numel():
        rows = y.numel() // y.shape[-1]
        _run("to_", (x, None, *norm[:2], None, y), norm[2], rows=rows, window=(*x.shape[1:3], window, shift))
    return y


def norm_rows(
    x: torch.Tensor, weight: torch.Tensor | None, bias: torch.Tensor | None, eps: float, *, bias_free: bool = False
) -> torch.Tensor:
    """LayerNorm of fp16 rows `[..., C]` in fp16, under autocast too (PyTorch's returns fp32 there).

    `bias_free`: Restormer's variant `x * rstd * weight`, which keeps the mean.
    """
    if not x.numel():
        return torch.empty_like(x)
    y = _norm(x, weight, bias, eps, _BIAS_FREE if bias_free else _LAYER)
    if y is None:
        msg = f"torch_ln: expected CUDA rows of 4 n <= {MAX_CHANNELS} channels and affine parameters of their dtype"
        raise ValueError(msg)
    return y


def affine16(mod: nn.LayerNorm) -> tuple[torch.Tensor, torch.Tensor]:
    """The fp16 roundings of `mod`'s float32 weight and bias, made once."""
    w = mod.__dict__.get("_affine16")
    if w is None:
        w = mod.__dict__["_affine16"] = (mod.weight.detach().half(), mod.bias.detach().half())
    return w


def norm16(mod: nn.LayerNorm, x: torch.Tensor) -> torch.Tensor:
    """`mod(x)` of fp16 rows in fp16, where autocast makes a float32 copy and a float32 result."""
    return norm_rows(x, *affine16(mod), mod.eps)


def _half_forward(self: nn.LayerNorm, x: torch.Tensor) -> torch.Tensor:
    y = _norm(x, *affine16(self), self.eps) if x.dtype is torch.float16 else None
    return nn.LayerNorm.forward(self, x) if y is None else y


def half_norms(net: nn.Module) -> None:
    """`norm16` for the fp16 rows our kernel takes in every plain `nn.LayerNorm` of `net`: no float32 under autocast."""
    for m in net.modules():
        if is_base(m, nn.LayerNorm) and len(m.normalized_shape) == 1 and m.bias is not None:
            override(m, _half_forward)


def response_scale(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """The factors of ConvNeXt V2's response norm of fp16 rows: `1 + weight * g / (mean(g) + eps)`, fp32 `[C]`.

    `x`: `[..., C]`, C a multiple of 8; `weight`: fp16 `[C]`; `g`: the norm of each channel over all rows.
    """
    c = x.shape[-1]
    packed = x.numel() and x.is_contiguous() and not x.data_ptr() % 16
    if c % 8 or not packed or not x.dtype == weight.dtype == torch.float16:
        msg = f"response_scale needs aligned fp16 rows of 8 n channels, got {tuple(x.shape)} {x.dtype}"
        raise ValueError(msg)
    rows, lib = x.numel() // c, load(x.device)
    parts = -(-rows // 256)
    squares, scale = x.new_empty((parts, c), dtype=torch.float32), x.new_empty(c, dtype=torch.float32)
    lib.launch("grn_squares", (-(-c // 32), parts, 1), (_THREADS, 1, 1), x, squares, rows, c)
    lib.launch("grn_scale", (1, 1, 1), (_THREADS, 1, 1), squares, weight, scale, parts, c, eps)
    return scale


TORCH_OPS = {"layer_norm": layer_norm, "rms_norm": rms_norm}  # `_core.torch_ops`: during a `kernels` call
