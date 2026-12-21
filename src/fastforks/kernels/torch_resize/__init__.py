"""PyTorch-exact bilinear and antialiased bilinear resizes of NCHW planes (`resize.cu`): bit-equal to `F.interpolate`.

ATen's CUDA kernels are far from bandwidth bound on image-sized planes (RTX 5060 Ti: the 320 x 320 -> 1080 x 1920 fp32
bilinear upsample 140 us for an 8 MB write, the antialiased 1080 x 1920 x 3 -> 320 x 320 downsample 125 us for a
25 MB read). These kernels do the same float32 operations in the same order: `bilinear` (align_corners=False),
`antialias` (bilinear filter, align_corners=False), `minmax` + `bilinear(norm=...)` (resize a min-max normalised map
without writing it), `antialias(..., part=...)` + `norm_cl` (u2net's network input), `bilinear_minmax` (min-max of a
resized map), `bilinear_cl` (isnet's network input), `resize_crop` (the classification input) and `pil_cl` (Pillow's
two passes in one launch: the RT-DETR family input).
"""

from __future__ import annotations

import functools
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from fastforks._core.kernels import cubin_library

if TYPE_CHECKING:
    from collections.abc import Sequence

_BL = "ppp" + "i" * 6 + "ff"
_AA = "ppppppp" + "i" * 8
SIGNATURES = {
    "bl_f": _BL,
    "bl_h": _BL,
    "bl_norm_h": _BL,
    "bl_norm_f": _BL,
    "minmax_h": "pplf",
    "minmax_f": "pplf",
    "aa_table": "ppiifiii",
    "aa_f": _AA,
    "aa_h": _AA,
    "norm_cl": "pppiif" + "f" * 6,
    "blmm_h": "pp" + "i" * 4 + "ff",
    "blmm_f": "pp" + "i" * 4 + "ff",
    "bl_mmnorm_h": "pppif" + "i" * 4 + "ff",
    "bl_mmnorm_f": "pppif" + "i" * 4 + "ff",
    "bl_cl": "pp" + "i" * 4 + "ff" + "f" * 6,
    "aa_crop": "ppppppp" + "i" * 11 + "f" * 7,
    "aa_rows": "pppp" + "i" * 7,
    "pil2_cl": "ppppppp" + "i" * 11,
}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
_SUFFIX = {torch.float32: "f", torch.float16: "h"}
_SEPARATE = 64  # `resize_crop`: taps per pixel above which the x pass is shared by the window's rows
_MAX_TAPS = 64  # antialias span per output index (downscale <= 31.5); larger: F.interpolate
_BX, _BY = 32, 8
_ROW = (256, 1, 1)  # bilinear kernels: one row of threads per block, output rows strided over the blocks
_TABLE_CACHE_SIZE = 64  # bounded across devices, input sizes and producing streams


def supported(x: torch.Tensor) -> bool:
    """Whether the resizes take `x`: contiguous CUDA NCHW float32 / float16 (fp16 bilinear output: `bilinear`)."""
    return x.is_cuda and x.ndim == 4 and x.dtype in _SUFFIX and x.is_contiguous() and x.numel() > 0  # noqa: PLR2004


def _scale(n_in: int, n_out: int) -> float:
    """ATen's `(float) in / out` (a float32 division, not a rounded float64 one)."""
    return float(np.float32(n_in) / np.float32(n_out))


@functools.cache
def _sms(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _rows(oh: int, device: torch.device) -> int:
    """Blocks of a row-strided bilinear launch (16 per SM; 1024² -> 1080 x 1920 fp32: 20 us, 32 x 8 tiles 62 us)."""
    return min(oh, 16 * _sms(device))


def _grid(oh: int, ow: int, planes: int = 1) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    return (-(-ow // _BX), -(-oh // _BY), planes), (_BX, _BY, 1)


def bilinear(x: torch.Tensor, size: Sequence[int], norm: torch.Tensor | None = None) -> torch.Tensor:
    """`F.interpolate(x, size, mode="bilinear", align_corners=False)` of a `supported` x (same bits).

    With `norm` (`minmax` of x), the resize of `(x.float() - lo) / den` per image, as float32.
    """
    b, c, ih, iw = x.shape
    oh, ow = size
    dtype = torch.float32 if norm is not None else x.dtype
    y = torch.empty((b, c, oh, ow), dtype=dtype, device=x.device)
    kernel = f"bl_norm_{_SUFFIX[x.dtype]}" if norm is not None else f"bl_{_SUFFIX[x.dtype]}"
    planes = b * c
    grid = (_rows(oh, x.device), min(planes, 4), 1)
    load(x.device).launch(kernel, grid, _ROW, x, y, norm, planes, c, ih, iw, oh, ow, _scale(ih, oh), _scale(iw, ow))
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


def _table(
    n_in: int, n_out: int, dtype: torch.dtype, device: torch.device, *, cubic: bool = False
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Normalised antialias weights `[n_out, taps]` and spans `[n_out, 2]` (xmin, xsize) of one axis."""
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            # The capture owns its tables for replay, including after LRU eviction in other calls.
            return _make_table(n_in, n_out, dtype, device, cubic=cubic)
        stream = torch.cuda.current_stream(device).cuda_stream
        return _stream_table(n_in, n_out, dtype, device, stream, cubic=cubic)


@functools.lru_cache(maxsize=_TABLE_CACHE_SIZE)
def _stream_table(
    n_in: int, n_out: int, dtype: torch.dtype, device: torch.device, _stream: int, *, cubic: bool
) -> tuple[torch.Tensor, torch.Tensor, int]:
    # The table kernel is asynchronous. A different stream can build its own weights without waiting.
    return _make_table(n_in, n_out, dtype, device, cubic=cubic)


def _make_table(
    n_in: int, n_out: int, dtype: torch.dtype, device: torch.device, *, cubic: bool
) -> tuple[torch.Tensor, torch.Tensor, int]:
    scale = _scale(n_in, n_out)
    taps = _taps(scale, cubic=cubic)
    w = torch.empty((n_out, taps), dtype=torch.float32, device=device)
    span = torch.empty((n_out, 2), dtype=torch.int32, device=device)
    half = int(dtype == torch.float16)
    load(device).launch(
        "aa_table", (-(-n_out // 128), 1, 1), (128, 1, 1), w, span, n_in, n_out, scale, taps, half, int(cubic)
    )
    return w, span, taps


def antialias_supported(x: torch.Tensor, size: tuple[int, int]) -> bool:
    """Whether `antialias` takes this resize."""
    taps = (_taps(_scale(i, o), cubic=False) for i, o in zip(x.shape[2:], size, strict=True))
    return supported(x) and all(t <= _MAX_TAPS for t in taps)


def antialias(x: torch.Tensor, size: tuple[int, int], part: torch.Tensor | None = None) -> torch.Tensor:
    """`F.interpolate(x, size, mode="bilinear", align_corners=False, antialias=True)` (same bits).

    `part` (`[B, blocks(size)]` float32): also each block's maximum of every image, for `norm_cl`.
    """
    b, c, ih, iw = x.shape
    oh, ow = size
    wy, sy, ny = _table(ih, oh, x.dtype, x.device)
    wx, sx, nx = _table(iw, ow, x.dtype, x.device)
    y = torch.empty((b, c, oh, ow), dtype=x.dtype, device=x.device)
    grid, block = _grid(oh, ow)
    load(x.device).launch(
        f"aa_{_SUFFIX[x.dtype]}", grid, block, x, y, wx, sx, wy, sy, part, b, c, ih, iw, oh, ow, nx, ny
    )
    return y


def blocks(size: tuple[int, int]) -> int:
    """Blocks of an `antialias` launch to `size` (`part` entries per image)."""
    grid, _ = _grid(*size)
    return grid[0] * grid[1]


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
    then `* mul` or `(v - mean) / std` (`norm`); float32 RGB NCHW in and out. None: not taken.
    """
    b, c, ih, iw = x.shape
    top, left, oh, ow = box
    taps = [_taps(_scale(i, o), cubic=cubic) for i, o in ((ih, size[0]), (iw, size[1]))]
    if not (supported(x) and x.dtype == torch.float32 and c == 3 and max(taps) <= _MAX_TAPS):  # noqa: PLR2004 - RGB
        return None
    wy, sy, ny = _table(ih, size[0], x.dtype, x.device, cubic=cubic)
    wx, sx, nx = _table(iw, size[1], x.dtype, x.device, cubic=cubic)
    y = torch.empty((b, 3, oh, ow), dtype=torch.float32, device=x.device)
    mean, std = norm or ((0.0,) * 3, (1.0,) * 3)
    flags = int(cubic) | (2 if mul is not None else 0) | (4 if norm is not None else 0)
    lib, t, r0, rows = load(x.device), None, 0, 0
    if nx * ny > _SEPARATE:  # the x pass once per input row of the window's y spans, then the y pass
        rh, sup = _scale(ih, size[0]), (taps[0] - 1) / 2
        r0 = max(int(rh * (top + 0.5) - sup) - 2, 0)
        rows = min(int(rh * (top + oh - 0.5) + sup) + 3, ih) - r0
        t = torch.empty((b * 3, rows, ow), dtype=torch.float32, device=x.device)
        lib.launch("aa_rows", *_grid(rows, ow, b * 3), x, t, wx, sx, ih, iw, ow, left, nx, r0, rows)
    args = (wx, sx, wy, sy, ih, iw, oh, ow, top, left, nx, ny, r0, rows, flags, mul or 1.0, *mean, *std)
    lib.launch("aa_crop", *_grid(oh, ow, b * 3), x, t, y, *args)
    return y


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
