"""PyTorch's 2-D resizes and average pools (`resize.cu`), the resizes with the same bits.

`interpolate` (bilinear, bicubic, nearest, antialiased), `avg_pool2d` and `adaptive_avg_pool2d` stand in for
`torch.nn.functional`'s functions during a `kernels` call (`TORCH_OPS`): ATen's CUDA kernels run one thread per value
and are far from bandwidth bound (RTX 5060 Ti: the 320 x 320 -> 1080 x 1920 fp32 bilinear upsample 140 us for an 8 MB
write, the antialiased 1080 x 1920 x 3 -> 320 x 320 downsample 125 us for a 25 MB read).

Resizes fused with the step before or after: `cat_resized` (into a concatenation), `minmax` + `bilinear(norm=...)`
(resize a min-max normalised map without writing it), `bilinear_minmax` (min-max of a resized map), `resize_crop`
(resize, crop, normalise: classification and features), `antialias(..., part=...)` + `norm_cl` (u2net's network input),
`bilinear_cl` (isnet's) and `pil_cl` (Pillow's two passes in one launch: the RT-DETR family's).
"""

from __future__ import annotations

import functools
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F

from fastforks._core.kernels import cubin_library, current_stream
from fastforks.kernels._gemm import stride_of

if TYPE_CHECKING:
    from collections.abc import Sequence

_RESIZE = "ppp" + "i" * 11 + "ffi"
_POOL = "pp" + "i" * 15
_AA = "pppppppp" + "i" * 11 + "f" * 7
_ROWS = "pppp" + "i" * 7
SIGNATURES = {
    **dict.fromkeys([f"resize_{k}" for k in ("h8", "f4", "h", "f", "norm_h", "norm_f")], _RESIZE),
    **dict.fromkeys([f"cubic_{k}" for k in ("h8", "f4", "h", "f")], _RESIZE),
    **dict.fromkeys([f"{f}_{k}" for f in ("avg", "sum") for k in ("h8", "f4", "h", "f")], _POOL),
    "minmax_h": "pplf",
    "minmax_f": "pplf",
    "aa_table": "ppiifiii",
    "aa_f": _AA,
    "aa_h": _AA,
    "aa_u": _AA,
    "aa_rows_f": _ROWS,
    "aa_rows_h": _ROWS,
    "aa_rows_u": _ROWS,
    "norm_cl": "pppiif" + "f" * 6,
    "blmm_h": "pp" + "i" * 4 + "ff",
    "blmm_f": "pp" + "i" * 4 + "ff",
    "bl_mmnorm_h": "pppif" + "i" * 4 + "ff",
    "bl_mmnorm_f": "pppif" + "i" * 4 + "ff",
    "bl_cl": "pp" + "i" * 4 + "ff" + "f" * 6,
    "pil2_cl": "ppppppp" + "i" * 11,
}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
_SUFFIX = {torch.float32: "f", torch.float16: "h"}
_BILINEAR, _ALIGN, _NEAREST, _EXACT, _NHWC, _CUBIC = 0, 1, 2, 4, 8, 16  # `mode` of the kernels
_MODES: dict[tuple[str, bool | None], int] = {  # `interpolate`'s (mode, align_corners); any other pair is PyTorch's
    ("bilinear", None): _BILINEAR,
    ("bilinear", False): _BILINEAR,
    ("bilinear", True): _ALIGN,
    ("bicubic", None): _CUBIC,
    ("bicubic", False): _CUBIC,
    ("bicubic", True): _CUBIC | _ALIGN,
    ("nearest", None): _NEAREST,
    ("nearest-exact", None): _EXACT,
}
_AA_CUBIC: dict[tuple[str, bool | None], bool] = {
    ("bilinear", None): False,
    ("bilinear", False): False,
    ("bicubic", None): True,
    ("bicubic", False): True,
}
_MAX_GRID, _MAX_PLANE = 65535, 1 << 31
_LARGE, _HUGE, _MANY = 16, 1200, 4096  # a warp sums `_LARGE` inputs, of `_MANY` averages from `_HUGE`; else a thread
# Outside a graph PyTorch's kernels do what they end as soon as ours: their host code is 20-40 us faster in a model
_SHORT = 1.2e6  # up to so many values of a map (bicubic: a quarter, pools: a third)
_PLANES = 64  # fixed: but bilinear resizes of more NCHW planes (0.35 us each, of any size)
_IMAGE = 128  # output pixels per row above which PyTorch's bicubic is as fast for a few planes
_SEPARATE, _TAPS = 64, 20e6  # antialiased taps per pixel, bicubic taps above which the output's rows share the x pass
_FEW, _VALUE, _QUICK = 200, 40, 75e6  # antialiased: up to `_FEW` taps per value, `_QUICK` with `_VALUE` more for each
_MAX_TAPS = 256  # antialias span per output index (downscale <= 127, bicubic 63); larger: F.interpolate
_BX, _BY = 32, 8
_PER_SM = 8  # blocks of a launch per SM
_THREADS = 256  # of a block, at most
_ROW = (_THREADS, 1, 1)
_TABLE_CACHE_SIZE = 64  # bounded across devices, input sizes and producing streams


def supported(x: torch.Tensor) -> bool:
    """Whether the resizes take `x`: contiguous CUDA NCHW float32 / float16 (fp16 bilinear output: `bilinear`)."""
    return x.is_cuda and x.ndim == 4 and x.dtype in _SUFFIX and x.is_contiguous() and x.numel() > 0  # noqa: PLR2004


def _scale(n_in: int, n_out: int, mode: int = 0) -> float:
    """ATen's `(float) in / out` (a float32 division, not a rounded float64 one)."""
    if mode & _ALIGN:
        return float(np.float32(n_in - 1) / np.float32(n_out - 1)) if n_out > 1 else 0.0
    return float(np.float32(n_in) / np.float32(n_out))


@functools.cache
def _sms(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _rows(oh: int, device: torch.device) -> int:
    """Blocks of a row-strided bilinear launch (16 per SM; 1024² -> 1080 x 1920 fp32: 20 us, 32 x 8 tiles 62 us)."""
    return min(oh, 16 * _sms(device))


def _grid(oh: int, ow: int, planes: int = 1) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    return (-(-ow // _BX), -(-oh // _BY), planes), (_BX, _BY, 1)


_torch_interpolate = F.interpolate  # PyTorch's own: during a call these names are ours
_torch_adaptive_avg_pool2d, _torch_avg_pool2d = torch._C._nn.adaptive_avg_pool2d, torch._C._nn.avg_pool2d  # noqa: SLF001


def _ours(x: torch.Tensor) -> bool:
    """Whether a `torch.nn.functional` call is a model's (inference mode), of maps the kernels can take."""
    return x.is_cuda and x.ndim == 4 and x.dtype in _SUFFIX and torch.is_inference_mode_enabled() and x.numel() > 0  # noqa: PLR2004


def _pair(v: Any, *types: type) -> tuple[Any, Any] | None:  # noqa: ANN401
    """`v` twice or its two items, if they are Python numbers of `types`."""
    if type(v) in types:  # exact type: not a module
        return v, v
    if not isinstance(v, tuple | list) or len(v) != 2:  # noqa: PLR2004
        return None
    return (v[0], v[1]) if type(v[0]) in types and type(v[1]) in types else None  # exact type: not a module


# (shape, strides, whether at a 16-byte address, type) of a map: with the device, all that a launch depends on
_Map = tuple[tuple[int, ...], tuple[int, ...], bool, torch.dtype]
# output shape and layout, (kernel, grid, block), scalars
_Plan = tuple[
    tuple[int, ...], torch.memory_format, tuple[str, tuple[int, int, int], tuple[int, int, int]], tuple[Any, ...]
]


def _map(x: torch.Tensor) -> _Map:
    return x.shape, x.stride(), x.data_ptr() % 16 == 0, x.dtype


def _form(x: _Map) -> torch.memory_format:
    """Channels-last if PyTorch takes x for that (or for a channel slice of such a map), by its strides."""
    cl = x[1][1] == 1 and x[1][3] >= x[0][1]
    return torch.channels_last if cl else torch.contiguous_format


@functools.lru_cache(maxsize=4096)
def _layout(x: _Map) -> tuple[str, int, int, int] | None:
    """How the kernels take a map: vector type, planes, vectors per pixel, pixel stride in vectors; None: not."""
    (n, c, h, w), stride, aligned, dtype = x
    kind, step = ("h", 8) if dtype is torch.float16 else ("f", 4)
    ld = stride_of(x[0], stride) if _form(x) is torch.channels_last else 0
    if c == 1 or not ld:
        dense = c * h * w, h * w, w, 1
        if all(m == 1 or s == d for m, s, d in zip(x[0], stride, dense, strict=True)):
            return kind, n * c, 1, 1
    if not ld:
        return None
    return (f"{kind}{step}", n, c // step, ld // step) if aligned and c % step == ld % step == 0 else (kind, n, c, ld)


def _spread(
    oh: int, ow: int, packs: int, planes: int, device: torch.device
) -> tuple[int, tuple[int, int, int], int, int] | None:
    """Blocks and block of a launch over the outputs of `planes`; how many blocks share a row, groups of planes."""
    if packs > _THREADS or oh * planes >= 1 << 31:
        return None
    most, full = _PER_SM * _sms(device), -(-ow // (_THREADS // packs))
    side = -(-ow // full) * packs  # equal parts of a row
    lanes = min(_THREADS // side, planes)
    cols, parts = min(full, -(-most // oh)), -(-planes // lanes)
    if parts > -(-most // (oh * cols)):  # planes share a thread: a pixel of all of them, then the next one
        most, cols = 2 * most, full
        parts = min(parts, -(-most // (oh * cols)))
    return min(oh * cols * parts, most), (side, lanes, 1), cols, parts * lanes


def interpolate(  # noqa: PLR0913, PLR0917 - PyTorch's signature
    input: torch.Tensor,  # noqa: A002 - PyTorch's name
    size: Any = None,  # noqa: ANN401 - an int or two
    scale_factor: Any = None,  # noqa: ANN401 - a number or two
    mode: str = "nearest",
    align_corners: bool | None = None,  # noqa: FBT001
    recompute_scale_factor: bool | None = None,  # noqa: FBT001
    antialias: bool = False,  # noqa: FBT001, FBT002
    *,
    every: bool = False,
) -> torch.Tensor:
    """`torch.nn.functional.interpolate`."""
    if input.is_cuda and input.ndim == 4 and torch.is_inference_mode_enabled():  # noqa: PLR2004
        to = tuple(size) if type(size) is list else size  # exact type: not a module
        by = tuple(scale_factor) if type(scale_factor) is list else scale_factor  # exact type: not a module
        every = every and torch._C._cuda_isCurrentStreamCapturing()  # noqa: SLF001 - eager calls: the same bits
        how = mode, align_corners, recompute_scale_factor, antialias
        if call := _taken(input.shape, input.dtype, to, by, *how, cl=input.stride(1) == 1, every=every):
            x = input  # under autocast, by its rule, in float32
            if x.dtype is torch.float16 and torch.is_autocast_enabled("cuda"):
                x = x.float()
            y = _antialiased_as(x, call[0], cubic=call[2]) if antialias else _resized(x, *call)
            if y is not None:
                return y
    return _torch_interpolate(input, size, scale_factor, mode, align_corners, recompute_scale_factor, antialias)


@functools.lru_cache(maxsize=4096)
def _taken(  # noqa: PLR0913, PLR0917 - `interpolate`'s arguments
    shape: tuple[int, ...],
    dtype: torch.dtype,
    size: Any,  # noqa: ANN401
    scale_factor: Any,  # noqa: ANN401
    mode: str,
    align_corners: bool | None,  # noqa: FBT001
    recompute: bool | None,  # noqa: FBT001
    antialias: bool,  # noqa: FBT001
    *,
    cl: bool,
    every: bool,
) -> tuple[Any, Any, int] | None:
    """(size, factors, `mode` of the kernels or whether antialiased bicubic) of a resize; None: PyTorch's.

    `every`: also those that PyTorch ends as soon.
    """
    kind, to, by = (mode, align_corners), _pair(size, int), _pair(scale_factor, int, float)
    out = (math.floor(shape[2] * by[0]), math.floor(shape[3] * by[1])) if by else to
    if out is None or dtype not in _SUFFIX or 0 in shape or None not in {size, scale_factor} or (size and recompute):
        return None
    if recompute:
        to, by = out, None
    if antialias:
        cubic = _AA_CUBIC.get(kind)
        return (to, None, cubic) if to and cubic is not None and _aa_faster(shape, to, cubic=cubic) else None
    if (code := _MODES.get(kind)) is None:
        return None
    planes = shape[0] * shape[1]
    short = planes * max(shape[2] * shape[3], math.prod(out)) <= (_SHORT / 4 if code & _CUBIC else _SHORT)
    return None if short and not every and (cl or planes <= _PLANES or code > _ALIGN) else (to, by, code)


@functools.lru_cache(maxsize=4096)
def _resize_plan(  # noqa: PLR0913, PLR0917
    x: _Map,
    size: tuple[int, int] | None,
    by: tuple[float, float] | None,
    mode: int,
    device: torch.device,
    ly: int = 0,
) -> _Plan | None:
    """The resize to `size` or by the factors `by`; None: not taken.

    `ly`: the output's pixel stride in vectors, if it is not dense.
    """
    (n, c, ih, iw), at = x[0], _layout(x)
    oh, ow = size or ((int(ih * by[0]), int(iw * by[1])) if by else (0, 0))
    if at is None or min(oh, ow) <= 0:
        return None
    kind, planes, packs, lx = at
    if mode & _CUBIC and len(kind) == 1 and planes * packs > 1 and ow > _IMAGE:
        return None
    ly = ly or packs
    if max(ih * iw * lx, oh * ow * ly) >= _MAX_PLANE or (spread := _spread(oh, ow, packs, planes, device)) is None:
        return None
    if (oh, ow) == (ih, iw):  # ATen: a copy
        mode, rh, rw = _NEAREST, 1.0, 1.0
    elif by and not mode & _ALIGN:
        rh, rw = float(np.float32(1.0 / by[0])), float(np.float32(1.0 / by[1]))
    else:
        rh, rw = _scale(ih, oh, mode), _scale(iw, ow, mode)
    if mode in {_NEAREST, _EXACT}:  # ATen: the index itself along an unchanged side
        rh, rw = 1.0 if oh == ih else rh, 1.0 if ow == iw else rw
    if planes == n and c >= 16 and x[3] is torch.float32 and mode <= _ALIGN:  # noqa: PLR2004 - fewer channels: ATen's NCHW kernel
        mode |= _NHWC
    args = (c, planes, ih, iw, oh, ow, packs, lx, ly, *spread[2:], rh, rw, mode)
    kernel = f"{'cubic' if mode & _CUBIC else 'resize'}_{kind}"
    return (n, c, oh, ow), _form(x), (kernel, (spread[0], 1, 1), spread[1]), args


def _resized(x: torch.Tensor, size: Any, by: Any, mode: int) -> torch.Tensor | None:  # noqa: ANN401 - pairs or None
    """A resize without antialiasing in x's layout; None: not taken."""
    at, device = _map(x), x.device
    plan = _resize_plan(at, size, by, mode, device)
    if plan is None and _layout(at) is None:  # rows or images apart, as every other one of a batch
        x = x.contiguous(memory_format=_form(at))
        plan = _resize_plan(_map(x), size, by, mode, device)
    if plan is None:
        return None
    y = torch.empty(plan[0], dtype=x.dtype, device=device, memory_format=plan[1])
    load(device).launch(*plan[2], x, y, None, *plan[3])
    return y


def cat_resized(skip: torch.Tensor, x: torch.Tensor, *, align_corners: bool = False) -> torch.Tensor:
    """`torch.cat([skip, F.interpolate(x, skip's size, mode="bilinear")], 1)`, channels-last, resized in place.

    `skip` is copied into the first channels; the resize writes its channels straight into the rest (no resized
    temporary, no second copy). Otherwise (skip channels % 8 != 0, ...) `interpolate` and a PyTorch `cat`.
    """
    (n, k, oh, ow), c = skip.shape, x.shape[1]
    if not (_ours(x) and x.dtype is skip.dtype is torch.float16 and x.shape[0] == n and k % 8 == c % 8 == 0):
        up = interpolate(x, (oh, ow), mode="bilinear", align_corners=align_corners)
        return torch.cat([skip, up], 1).contiguous(memory_format=torch.channels_last)
    out = torch.empty((n, k + c, oh, ow), dtype=x.dtype, device=x.device, memory_format=torch.channels_last)
    out[:, :k].copy_(skip)
    resize_into(out[:, k:], x, align_corners=align_corners)
    return out


def resize_into(out: torch.Tensor, x: torch.Tensor, *, align_corners: bool = False) -> None:
    """The bilinear resize of `x` to the size of `out`: a map, or some channels of a wider channels-last one.

    Straight into `out` where both have the same vectors (fp16: channels % 8 == 0, from a multiple of 8), else copied.
    """
    if out.shape == x.shape:  # PyTorch copies a same-size resize
        out.copy_(x)
        return
    mode, at, to, plan = _ALIGN if align_corners else _BILINEAR, _layout(_map(x)), _layout(_map(out)), None
    if _ours(x) and out.device == x.device and at and to and at[:3] == to[:3]:
        plan = _resize_plan(_map(x), (out.shape[2], out.shape[3]), None, mode, x.device, to[3])
    if plan is None:
        out.copy_(interpolate(x, out.shape[2:], mode="bilinear", align_corners=align_corners))
    else:
        load(x.device).launch(*plan[2], x, out, None, *plan[3])


def adaptive_avg_pool2d(
    input: torch.Tensor,  # noqa: A002 - PyTorch's name
    output_size: Any,  # noqa: ANN401 - an int or two, None: the input's
    *,
    every: bool = False,
) -> torch.Tensor:
    """`torch.nn.functional.adaptive_avg_pool2d` with float32 sums."""
    size = _pair(output_size, int)
    y = _pooled(input, size, (0,) * 7, every=every) if size and _ours(input) else None
    if y is not None:
        return y
    size = size or [n or m for n, m in zip(output_size, input.shape[-2:], strict=True)]
    return _torch_adaptive_avg_pool2d(input, size)


def avg_pool2d(  # noqa: PLR0913, PLR0917 - PyTorch's signature
    input: torch.Tensor,  # noqa: A002 - PyTorch's name
    kernel_size: Any,  # noqa: ANN401 - an int or two
    stride: Any = None,  # noqa: ANN401 - an int or two, None: the kernel's
    padding: Any = 0,  # noqa: ANN401 - an int or two
    ceil_mode: bool = False,  # noqa: FBT001, FBT002
    count_include_pad: bool = True,  # noqa: FBT001, FBT002
    divisor_override: int | None = None,
    *,
    every: bool = False,
) -> torch.Tensor:
    """`torch.nn.functional.avg_pool2d`."""
    if divisor_override is None and _ours(input):
        k, p = _pair(kernel_size, int), _pair(padding, int)
        s = _pair(stride, int) or (k if stride is None else None)
        if k and s and p and min(*k, *s) > 0 and 0 <= 2 * p[0] <= k[0] and 0 <= 2 * p[1] <= k[1]:
            steps = [divmod(n + 2 * b - a, c) for n, a, b, c in zip(input.shape[2:], k, p, s, strict=True)]
            if not ceil_mode or steps[0][1] == steps[1][1] == 0:  # else windows across the border
                window = (*k, *s, *p, k[0] * k[1] if count_include_pad else 0)
                y = _pooled(input, (steps[0][0] + 1, steps[1][0] + 1), window, every=every)
                if y is not None:
                    return y
    args = kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override
    return _torch_avg_pool2d(input, *args)


@functools.lru_cache(maxsize=4096)
def _pool_plan(
    x: _Map, size: tuple[int, int], window: tuple[int, ...], device: torch.device, *, every: bool
) -> _Plan | None:
    """The average pool of a map to `size`; `window`: `resize.cu`'s (0: adaptive). None: not taken."""
    (n, c, h, w), (p, q), at = x[0], size, _layout(x)
    if at is None or at[2] != at[3] or min(p, q) <= 0 or max(h * w, p * q) * at[2] >= _MAX_PLANE:
        return None
    kind, planes, packs, _ = at
    inputs = window[0] * window[1] or -(-h // p) * -(-w // q)
    if not every and max(h * w, p * q) * planes * packs * (int(kind[1:] or 1)) <= _SHORT / 3:
        return None
    if p * q == 1 and not window[0] and (not every or planes > 1 or inputs > _HUGE):  # PyTorch's reduction is as fast
        return None
    if inputs >= _LARGE and (inputs >= _HUGE or p * q * packs * planes < _MANY) and max(p * q, planes) <= _MAX_GRID:
        launch = f"sum_{kind}", (-(-packs // 8), p * q, planes), (32, min(packs, 8), 1)
        return (n, c, p, q), _form(x), launch, (planes, h, w, packs, p, q, 1, 1, *window)
    if (spread := _spread(p, q, packs, planes, device)) is None:
        return None
    launch = f"avg_{kind}", (spread[0], 1, 1), spread[1]
    return (n, c, p, q), _form(x), launch, (planes, h, w, packs, p, q, *spread[2:], *window)


def _pooled(x: torch.Tensor, size: tuple[int, int], window: tuple[int, ...], *, every: bool) -> torch.Tensor | None:
    """`_pool_plan`'s average pool in x's layout; None: not taken."""
    device = x.device
    if (plan := _pool_plan(_map(x), size, window, device, every=every)) is None:
        return None
    y = torch.empty(plan[0], dtype=x.dtype, device=device, memory_format=plan[1])
    load(device).launch(*plan[2], x, y, *plan[3])
    return y


def bilinear(x: torch.Tensor, size: Sequence[int], norm: torch.Tensor | None = None) -> torch.Tensor:
    """`F.interpolate(x, size, mode="bilinear", align_corners=False)` of a `supported` x (same bits).

    With `norm` (`minmax` of x), the resize of `(x.float() - lo) / den` per image, as float32.
    """
    if norm is None:
        return interpolate(x, tuple(size), mode="bilinear")
    y = torch.empty((*x.shape[:2], *size), dtype=torch.float32, device=x.device)
    plan = _resize_plan(_map(x), (size[0], size[1]), None, _BILINEAR, x.device)
    if plan is None:
        msg = f"torch_resize: no resize of {tuple(x.shape)} to {tuple(size)}"
        raise ValueError(msg)
    _, _, (kernel, grid, block), args = plan
    load(x.device).launch(kernel.replace("_", "_norm_"), grid, block, x, y, norm, *args)
    return y


def bilinear_minmax(x: torch.Tensor, size: Sequence[int], tiny: float) -> torch.Tensor:
    """float32 `(y - lo) / (hi - lo).clamp_min(tiny)` of `y = bilinear(x.float(), size)`, lo / hi per image.

    x is `[B, 1, h, w]`. Two passes over the small input: the per-block min / max of y (not written), then y normalised.
    """
    b, _, ih, iw = x.shape
    oh, ow = size
    g, g2 = min(oh, 4 * _sms(x.device)), _rows(oh, x.device)
    part = torch.empty((b, g, 2), dtype=torch.float32, device=x.device)
    y = torch.empty((b, 1, oh, ow), dtype=torch.float32, device=x.device)
    lib, sfx, rh, rw = load(x.device), _SUFFIX[x.dtype], _scale(ih, oh), _scale(iw, ow)
    lib.launch(f"blmm_{sfx}", (g, b, 1), _ROW, x, part, ih, iw, oh, ow, rh, rw)
    lib.launch(f"bl_mmnorm_{sfx}", (g2, b, 1), _ROW, x, part, y, g, tiny, ih, iw, oh, ow, rh, rw)
    return y


def bilinear_cl(
    x: torch.Tensor, size: tuple[int, int], mean: tuple[float, ...], std: tuple[float, ...]
) -> torch.Tensor:
    """fp16 channels-last `((bilinear(x, size) - mean) / std)` of float32 RGB NCHW `x` (same bits as torch)."""
    b, _, ih, iw = x.shape
    oh, ow = size
    y = torch.empty((b, 3, oh, ow), dtype=torch.float16, device=x.device, memory_format=torch.channels_last)
    rh, rw = _scale(ih, oh), _scale(iw, ow)
    grid, block = _grid(oh, ow, b)
    load(x.device).launch("bl_cl", grid, block, x, y, ih, iw, oh, ow, rh, rw, *mean, *std)
    return y


def minmax(x: torch.Tensor, tiny: float) -> torch.Tensor:
    """`[B, 2]` float32: per image (dim 0) of a contiguous x the min and `max(max - min, tiny)` (NaN propagates)."""
    out = torch.empty((x.shape[0], 2), dtype=torch.float32, device=x.device)
    load(x.device).launch(f"minmax_{_SUFFIX[x.dtype]}", (x.shape[0], 1, 1), (1024, 1, 1), x, out, x[0].numel(), tiny)
    return out


def _taps(scale: float, *, cubic: bool) -> int:
    """ATen's `ceilf(support) * 2 + 1` (support: `interp_size / 2 * max(scale, 1)`)."""
    return math.ceil((2.0 if cubic else 1.0) * max(scale, 1.0)) * 2 + 1


def _tables(
    n_in: tuple[int, int], n_out: tuple[int, int], dtype: torch.dtype, device: torch.device, *, cubic: bool = False
) -> tuple[torch.Tensor, ...]:
    """Normalised antialias weights `[n_out, taps]` and spans `[n_out, 2]` (xmin, xsize) of both axes."""
    if torch._C._cuda_isCurrentStreamCapturing():  # noqa: SLF001
        # The capture owns its tables for replay, including after LRU eviction in other calls.
        return _make_tables(n_in, n_out, dtype, device, cubic=cubic)
    return _stream_tables(n_in, n_out, dtype, device, current_stream(), cubic=cubic)


@functools.lru_cache(maxsize=_TABLE_CACHE_SIZE)
def _stream_tables(
    n_in: tuple[int, int],
    n_out: tuple[int, int],
    dtype: torch.dtype,
    device: torch.device,
    _stream: int,
    *,
    cubic: bool,
) -> tuple[torch.Tensor, ...]:
    # The table kernel is asynchronous. A different stream can build its own weights without waiting.
    return _make_tables(n_in, n_out, dtype, device, cubic=cubic)


def _make_tables(
    n_in: tuple[int, int], n_out: tuple[int, int], dtype: torch.dtype, device: torch.device, *, cubic: bool
) -> tuple[torch.Tensor, ...]:
    found: list[torch.Tensor] = []
    for i, o in zip(n_in, n_out, strict=True):
        scale = _scale(i, o)
        taps = _taps(scale, cubic=cubic)
        w = torch.empty((o, taps), dtype=torch.float32, device=device)
        span = torch.empty((o, 2), dtype=torch.int32, device=device)
        half = int(dtype == torch.float16)
        load(device).launch("aa_table", (-(-o // 128), 1, 1), (128, 1, 1), w, span, i, o, scale, taps, half, int(cubic))
        found += w, span
    return tuple(found)


def antialias_supported(x: torch.Tensor, size: Sequence[int], *, cubic: bool = False) -> bool:
    """Whether `antialias` takes this resize."""
    return supported(x) and _fits(x.shape, (size[0], size[1]), cubic=cubic)


@functools.lru_cache(maxsize=4096)
def _fits(shape: tuple[int, ...], size: tuple[int, int], *, cubic: bool) -> bool:
    small = shape[0] * shape[1] <= _MAX_GRID and min(size) > 0
    return small and all(_taps(_scale(i, o), cubic=cubic) <= _MAX_TAPS for i, o in zip(shape[2:], size, strict=True))


@functools.lru_cache(maxsize=4096)
def _aa_faster(shape: tuple[int, ...], size: tuple[int, int], *, cubic: bool) -> bool:
    """Whether `_antialiased` takes a resize that PyTorch's kernel would end later."""
    if not _fits(shape, size, cubic=cubic):
        return False
    taps = math.prod(_taps(_scale(i, o), cubic=cubic) for i, o in zip(shape[2:], size, strict=True))
    return taps > _FEW or shape[0] * shape[1] * math.prod(size) * (taps + _VALUE) > _QUICK


@functools.lru_cache(maxsize=4096)
def _aa_plan(
    shape: tuple[int, ...], size: tuple[int, int], box: tuple[int, int, int, int] | None, *, cubic: bool
) -> tuple[tuple[Any, ...], tuple[Any, ...] | None]:
    """(shape, grid, block, scalars) of the output, and of the x pass where the output's rows share it."""
    b, c, ih, iw = shape
    top, left, oh, ow = box or (0, 0, *size)
    ny, nx = _taps(_scale(ih, size[0]), cubic=cubic), _taps(_scale(iw, size[1]), cubic=cubic)
    first, r0, rows = None, 0, 0
    if nx * ny > _SEPARATE or (cubic and nx * ny * b * c * oh * ow > _TAPS):  # once per input row of the y spans
        rh, sup = _scale(ih, size[0]), (ny - 1) / 2
        r0 = max(int(rh * (top + 0.5) - sup) - 2, 0)
        rows = min(int(rh * (top + oh - 0.5) + sup) + 3, ih) - r0
        first = (b * c, rows, ow), *_grid(rows, ow, b * c), (ih, iw, ow, left, nx, r0, rows)
    return ((b, c, oh, ow), *_grid(oh, ow, b * c), (ih, iw, oh, ow, top, left, nx, ny, r0, rows)), first


def _antialiased(  # noqa: PLR0913 - the resize, the window and the value map
    x: torch.Tensor,
    size: tuple[int, int],
    *,
    cubic: bool,
    box: tuple[int, int, int, int] | None = None,
    part: torch.Tensor | None = None,
    flags: int = 0,
    values: tuple[float, ...] = (1.0,) * 7,
) -> torch.Tensor:
    """The `box` (top, left, h, w) window of ATen's antialiased resize; `flags`, `values`: `aa_impl`'s value map."""
    device, t = x.device, None
    dtype = torch.float32 if x.dtype == torch.uint8 else x.dtype
    (shape, grid, block, args), first = _aa_plan(x.shape, size, box, cubic=cubic)
    wy, sy, wx, sx = _tables((args[0], args[1]), size, dtype, device, cubic=cubic)
    lib, kind = load(device), "u" if x.dtype == torch.uint8 else _SUFFIX[dtype]
    y = torch.empty(shape, dtype=dtype, device=device)
    if first:
        t = torch.empty(first[0], dtype=dtype, device=device)
        lib.launch(f"aa_rows_{kind}", first[1], first[2], x, t, wx, sx, *first[3])
    lib.launch(f"aa_{kind}", grid, block, x, t, y, wx, sx, wy, sy, part, *args, flags, *values)
    return y


def _antialiased_as(x: torch.Tensor, size: tuple[int, int], *, cubic: int) -> torch.Tensor:
    """The antialiased resize in x's layout."""
    y = _antialiased(x.contiguous(), size, cubic=bool(cubic))
    return y if x.is_contiguous() else y.contiguous(memory_format=_form(_map(x)))


def antialias(x: torch.Tensor, size: tuple[int, int], part: torch.Tensor | None = None) -> torch.Tensor:
    """`F.interpolate(x, size, mode="bilinear", align_corners=False, antialias=True)` (same bits).

    `part` (`[B, blocks(size)]` float32, RGB): also the maximum of each block of every image, for `norm_cl`.
    """
    return _antialiased(x, size, cubic=False, part=part)


def blocks(size: tuple[int, int]) -> int:
    """Blocks of an `antialias` launch of an RGB image to `size` (`part` entries per image)."""
    return math.prod(_grid(*size, 3)[0])


def norm_cl(
    x: torch.Tensor, part: torch.Tensor, tiny: float, mean: tuple[float, ...], std: tuple[float, ...]
) -> torch.Tensor:
    """fp16 channels-last `((x / max(x).clamp_min(tiny)) - mean) / std` of float32 RGB NCHW `x` (`antialias` part)."""
    b, c, h, w = x.shape
    y = torch.empty((b, c, h, w), dtype=torch.float16, device=x.device, memory_format=torch.channels_last)
    load(x.device).launch(
        "norm_cl", (-(-h * w // 256), b, 1), (256, 1, 1), x, part, y, h * w, part.shape[1], tiny, *mean, *std
    )
    return y


def resize_crop(  # noqa: PLR0913 - the resize, the window and the value map
    x: torch.Tensor,
    size: tuple[int, int],
    box: tuple[int, int, int, int],
    *,
    cubic: bool,
    mul: float | None = None,
    norm: tuple[tuple[float, ...], tuple[float, ...]] | None = None,
) -> torch.Tensor | None:
    """A window of an antialiased resize, mapped: the classification input (same bits as torch).

    The `box` (top, left, h, w) window of `F.interpolate(x, size, mode, antialias=True)` (bicubic: `.clamp(0, 1)`),
    then `* mul` or `(v - mean) / std` (`norm`); RGB NCHW, float32 or uint8 (as `x / 255`), float32 out. None: not
    taken.
    """
    taken = x.is_cuda and x.ndim == 4 and x.dtype in {torch.float32, torch.uint8} and x.is_contiguous()  # noqa: PLR2004
    if not taken or x.shape[1] != 3 or not x.numel() or not _fits(x.shape, size, cubic=cubic):  # noqa: PLR2004 - RGB
        return None
    mean, std = norm or ((0.0,) * 3, (1.0,) * 3)
    flags = int(cubic) | (2 if mul is not None else 0) | (4 if norm is not None else 0)
    return _antialiased(x, size, cubic=cubic, box=box, flags=flags, values=(mul or 1.0, *mean, *std))


def pil_cl(
    x: torch.Tensor,
    passes: list[tuple[bool, torch.Tensor, torch.Tensor]],
    *,
    affine: torch.Tensor | None = None,
    minus_bgr: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """`detr_ops.prepare` of `x / 255` in one launch from uint8 levels: Pillow's two passes, `/ 255`, float16 CL.

    `x` `[B, 3, H, W]` contiguous CUDA uint8; `passes` both axes as `pil_resize.pil_passes`. `affine` (float32
    `[1 / std, -mean / std]`): `level / 255` in float16, then `* a + b` in float32 (the DETR input). `minus_bgr`
    (float32 `[3]`): `level - mean` of the channels flipped to BGR (the R-CNN input), into `out[:, :, :OH, :OW]`
    (float16 channels-last, may be larger: the padded network input). Not checked (internal callers). None: not
    taken (one axis unchanged, other types, over 64 KiB of shared memory).
    """
    if not (x.is_cuda and x.ndim == 4 and x.dtype == torch.uint8 and x.is_contiguous()):  # noqa: PLR2004
        return None
    if len(passes) != 2 or not x.numel() or x.shape[1] != 3:  # noqa: PLR2004 - one pass per axis, RGB
        return None
    b, c, h, w = x.shape
    (v1, i1, k1), (_, i2, k2) = passes
    oh, ow = (i1.shape[0], i2.shape[0]) if v1 else (i2.shape[0], i1.shape[0])
    t1, t2 = i1.shape[1], i2.shape[1]
    # pass-two source indices one 32 x 32 tile reads: 31 steps of the scale, plus the taps and rounding
    span = int(31 * (w / ow if v1 else h / oh)) + t2 + 2
    smem = 256 * (t1 + t2) + (96 * span + 15) // 16 * 16 + 6144  # tables, pass-one values, output tile
    if smem > 64 << 10:
        return None
    y = out
    if y is None:
        y = torch.empty((b, oh, ow, c), dtype=torch.float16, device=x.device).permute(0, 3, 1, 2)
    mode, aff = (1, affine) if affine is not None else (2, minus_bgr) if minus_bgr is not None else (0, y)
    grid = (-(-ow // 32), -(-oh // 32), b)
    args = (h, w, oh, ow, t1, t2, int(v1), span, mode, y.shape[2], y.shape[3])
    load(x.device).launch("pil2_cl", grid, (_BX, _BY, 1), x, i1, k1, i2, k2, y, aff, *args, smem=smem)
    return y


TORCH_OPS = {  # `_core.torch_ops`: during a `kernels` call
    "interpolate": interpolate,
    "adaptive_avg_pool2d": adaptive_avg_pool2d,
    "avg_pool2d": avg_pool2d,
}
