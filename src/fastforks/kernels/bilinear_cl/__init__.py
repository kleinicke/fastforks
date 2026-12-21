"""`interpolate`: PyTorch's bilinear `F.interpolate` on fp16 channels-last maps, 16-byte channel packs per thread.

PyTorch's `upsample_bilinear2d_nhwc` kernel runs one thread per half; this one moves eight channels per load and
computes the source coordinates once per pixel (BiRefNet's 384 x 128 x 128 -> 256 x 256 decoder upsample on the
Orin Nano: 10.2 ms in PyTorch). Same arithmetic as PyTorch's kernel (fp32 lambdas, one rounding to fp16).
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn.functional as F

from fastforks._core.kernels import cubin_library

SIGNATURES = {"bilinear_cl": "ppiiiiiffii"}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


def supported(x: torch.Tensor) -> bool:
    """Whether `x` runs on the kernel: CUDA fp16 channels-last, channels % 8 (at most 8192), 16-byte aligned."""
    return (
        x.is_cuda
        and x.dtype == torch.float16
        and x.dim() == 4  # noqa: PLR2004
        and x.numel() > 0
        and x.shape[1] % 8 == 0
        and x.shape[1] // 8 <= 1024  # noqa: PLR2004 - one block holds a pixel's packs
        and x.shape[0] <= 65535  # noqa: PLR2004 - grid.z
        and x.is_contiguous(memory_format=torch.channels_last)
        and x.data_ptr() % 16 == 0
    )


def _scale(src: int, dst: int, align_corners: bool) -> float:  # noqa: FBT001
    """`area_pixel_compute_scale` (no scale factor) as fp32."""
    if align_corners:
        return float(np.float32(src - 1) / np.float32(dst - 1)) if dst > 1 else 0.0
    return float(np.float32(src) / np.float32(dst))


def interpolate(
    x: torch.Tensor,
    size: Sequence[int] | None = None,
    scale_factor: float | None = None,
    mode: str = "nearest",
    align_corners: bool | None = None,  # noqa: FBT001
    **kw: object,
) -> torch.Tensor:
    """`F.interpolate`: bilinear resizes of `supported` maps to a `size` on the kernel, everything else in PyTorch."""
    if mode != "bilinear" or size is None or scale_factor is not None or kw or not supported(x):
        return F.interpolate(x, size, scale_factor, mode, align_corners, **cast("dict[str, Any]", kw))
    n, c, h, w = x.shape
    oh, ow = (size, size) if isinstance(size, int) else (int(size[0]), int(size[1]))
    if (oh, ow) == (h, w) or oh > 65535:  # noqa: PLR2004 - PyTorch copies a same-size resize; grid.y
        return F.interpolate(x, size, scale_factor, mode, align_corners)
    out = torch.empty((n, c, oh, ow), dtype=x.dtype, device=x.device, memory_format=torch.channels_last)
    return _launch(x, out, bool(align_corners))


def _launch(x: torch.Tensor, out: torch.Tensor, ac: bool) -> torch.Tensor:  # noqa: FBT001
    n, c, h, w = x.shape
    oh, ow = out.shape[-2:]
    packs = c // 8
    rows = max(1, 256 // packs)
    args = (x, out, h, w, oh, ow, packs, _scale(h, oh, ac), _scale(w, ow, ac), int(ac), out.stride(3) // 8)
    load(x.device).launch("bilinear_cl", (-(-ow // rows), oh, n), (rows * packs, 1, 1), *args)
    return out


def cat_resized(skip: torch.Tensor, x: torch.Tensor, *, align_corners: bool = False) -> torch.Tensor:
    """`torch.cat([skip, F.interpolate(x, skip's size, mode="bilinear")], 1)`, channels-last, resized in place.

    `skip` is copied into the first channels; the resize writes its channels straight into the rest (no resized
    temporary, no second copy). Otherwise (skip channels % 8 != 0, ...) `interpolate` and a PyTorch `cat`.
    """
    n, k, oh, ow = skip.shape
    if not (supported(x) and k % 8 == 0 and skip.dtype == x.dtype and x.shape[0] == n and oh <= 65535):  # noqa: PLR2004 - grid.y
        up = interpolate(x, (oh, ow), mode="bilinear", align_corners=align_corners)
        return torch.cat([skip, up], 1).contiguous(memory_format=torch.channels_last)
    out = torch.empty((n, k + x.shape[1], oh, ow), dtype=x.dtype, device=x.device, memory_format=torch.channels_last)
    out[:, :k].copy_(skip)
    if (oh, ow) == x.shape[-2:]:  # PyTorch copies a same-size resize
        out[:, k:].copy_(x)
        return out
    _launch(x, out[:, k:], align_corners)
    return out
