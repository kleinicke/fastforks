"""Pillow-exact bilinear and bicubic resizes (8-bit images), bit-exact on any device."""

from __future__ import annotations

import functools
import math
from typing import TYPE_CHECKING

import torch

from fastforks._core.model import eager_in_compile
from fastforks._core.upload import retain_for_cuda_graph
from fastforks.kernels import pil_resample

if TYPE_CHECKING:
    from collections.abc import Sequence

PIL_BITS = 22  # fixed: Pillow `PRECISION_BITS` of the 8-bit resampling (32 - 8 - 2)


PIL_CUBIC = -0.5  # fixed: Pillow's bicubic filter parameter


def _filter(x: torch.Tensor, *, cubic: bool) -> torch.Tensor:
    """Pillow `bilinear_filter` / `bicubic_filter` (a = -0.5) of float64 offsets."""
    x = x.abs()
    if not cubic:
        return (1 - x).clamp(min=0)
    a = PIL_CUBIC
    near = ((a + 2) * x - (a + 3)) * x * x + 1
    far = (((x - 5) * x + 8) * x - 4) * a
    return torch.where(x < 1, near, torch.where(x < 2, far, 0.0))  # noqa: PLR2004 - the cubic's support


@functools.lru_cache(maxsize=64)
def _cached_pil_taps(
    n_in: int, n_out: int, device: torch.device, *, cubic: bool = False, short: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pillow `precompute_coeffs` + `normalize_coeffs_8bpc`: source indices, int weights `[n_out, K]`.

    `short`: PyTorch's weights for uint8 tensors, rounded to the bits that an int16 holds.
    """
    scale = n_in / n_out
    fs = max(scale, 1.0)  # the filter widens when downscaling (antialiasing)
    support = (2.0 if cubic else 1.0) * fs
    t = torch.arange(math.ceil(support) * 2 + 1, dtype=torch.float64)
    center = (torch.arange(n_out, dtype=torch.float64) + 0.5) * scale
    lo = (center - support + 0.5).trunc().clamp(min=0)
    n = (center + support + 0.5).trunc().clamp(max=n_in) - lo
    t = t[: int(n.max())]  # Pillow's trailing taps are zero for every output: skip them
    w = _filter((t + lo[:, None] - center[:, None] + 0.5) * (1 / fs), cubic=cubic)
    w = torch.where(t < n[:, None], w, 0.0)
    w = w / w.sum(1, keepdim=True)
    bits = PIL_BITS
    if short:
        bits = next(
            p for p in range(PIL_BITS + 1) if p == PIL_BITS or int(0.5 + float(w.max()) * 2 ** (p + 1)) >= 1 << 15
        )
    w = w * (1 << bits)
    k = (w + torch.where(w < 0, -0.5, 0.5)).trunc().to(torch.int32) << (PIL_BITS - bits)  # (int)(k * 2^22 +- 0.5)
    return (lo[:, None] + t).clamp(max=n_in - 1).to(device, torch.int64), k.to(device)


def _pil_taps(n_in: int, n_out: int, device: torch.device, *, cubic: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """A graph may still read both interpolation tables after the shared cache evicts this size."""
    tables = _cached_pil_taps(n_in, n_out, device, cubic=cubic)
    retain_for_cuda_graph(*tables)
    return tables


# data-dependent tap tables (lru_cache, int(max)): one clean graph break instead of dynamo tracing the loop
@eager_in_compile
def pil_bilinear(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Pillow `Image.resize(BILINEAR)` of a uint8-valued `[B, C, H, W]` tensor, bit-exact on any device.

    Two passes in Pillow's fixed-point arithmetic, each rounded to uint8; Pillow's pass order (vertical first only
    when the height shrinks by more than twice the width's reduction).
    """
    return _pil_resize(x, size, cubic=False)


@eager_in_compile
def pil_bicubic(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Pillow `Image.resize(BICUBIC)` (torchvision's PIL `Resize` default for bicubic), as `pil_bilinear`."""
    return _pil_resize(x, size, cubic=True)


def resize_rgb_levels(image: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Round normalized RGB once or keep byte inputs intact through the Pillow resize."""
    levels = image if image.dtype == torch.uint8 else image.mul(255).round_()
    return levels.float() if size == tuple(image.shape[-2:]) else pil_bilinear(levels, size)


def _resize_planes(x: torch.Tensor, size: tuple[int, int], *, cubic: bool) -> torch.Tensor:
    """Filter independent byte planes within the CPU thread budget, without a full int32 copy."""
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415 - CPU only

    import numpy as np  # noqa: PLC0415 - CPU only
    from PIL import Image  # noqa: PLC0415 - CPU only

    h, w = x.shape[-2:]
    nh, nw = size
    filt = Image.Resampling.BICUBIC if cubic else Image.Resampling.BILINEAR

    def write(src: np.ndarray, dst: np.ndarray) -> None:
        image = Image.fromarray(src)
        # Match the tensor path's rounding order even on older Pillow versions.
        if h - nh > max(0, 2 * (w - nw)) and w != nw:
            image = image.resize((w, nh), filt)
        np.copyto(dst, np.asarray(image.resize((nw, nh), filt)))

    out = torch.empty((*x.shape[:-2], nh, nw), dtype=torch.uint8, device="cpu")
    planes = x.resolve_neg().contiguous().flatten(0, 1).numpy()
    dests = out.flatten(0, 1).numpy()
    workers = min(len(planes), torch.get_num_threads(), 4)
    if workers > 1 and h * w >= 1_000_000:  # noqa: PLR2004 - amortize worker setup on megapixel images
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(write, planes, dests))
    else:
        for plane, dest in zip(planes, dests, strict=True):
            write(plane, dest)
    return out.float()


def _pil_resize(x: torch.Tensor, size: tuple[int, int], *, cubic: bool) -> torch.Tensor:
    (h, w), (nh, nw) = x.shape[-2:], size
    passes = [(-1, w, nw), (-2, h, nh)]
    if h - nh > max(0, 2 * (w - nw)):
        passes.reverse()
    if (
        x.dtype == torch.uint8
        and x.device.type == "cpu"
        and x.ndim == 4  # noqa: PLR2004 - BCHW
        and type(x) is torch.Tensor
        and h * w > nh * nw > 0
        and not torch.jit.is_tracing()
    ):
        return _resize_planes(x, size, cubic=cubic)
    # On a byte input multiply only the gathered taps by the int32 weights.
    # This avoids converting every input element when reducing an image.
    byte = x.dtype == torch.uint8 and x.device.type in ("cpu", "cuda")
    if not byte:
        x = x.to(torch.int32)
    for dim, n_in, n_out in passes:
        if n_in == n_out:
            continue
        idx, k = _pil_taps(n_in, n_out, x.device, cubic=cubic)
        k = k.view(*k.shape, *[1] * (-1 - dim))  # weights broadcast along the rows pass's width
        first = x.index_select(dim, idx[:, 0])
        acc = first * k[:, 0] if first.dtype == torch.uint8 else first.mul_(k[:, 0])
        del first
        acc.add_(1 << (PIL_BITS - 1))
        for j in range(1, idx.shape[1]):
            acc.addcmul_(x.index_select(dim, idx[:, j]), k[:, j])
        x = (
            acc.bitwise_right_shift_(PIL_BITS).clamp_(0, 255)
            if byte
            else acc.div_(1 << PIL_BITS, rounding_mode="floor").clamp_(0, 255)
        )
    return x.float()


def pil_passes(
    shape: Sequence[int], size: tuple[int, int], device: torch.device, *, cubic: bool = False
) -> list[tuple[bool, torch.Tensor, torch.Tensor]]:
    """The resized axes of `shape[-2:]` -> `size` in Pillow's pass order: (vertical, source indices, int weights)."""
    (h, w), (nh, nw) = shape[-2:], size
    passes = [(False, w, nw), (True, h, nh)]
    if h - nh > max(0, 2 * (w - nw)):
        passes.reverse()
    return [(v, *_pil_taps(n_in, n_out, device, cubic=cubic)) for v, n_in, n_out in passes if n_in != n_out]


def pil_bicubic_cuda(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Pillow's two fixed-point passes with a single CUDA launch per resized axis."""
    for vertical, indices, weights in pil_passes(x.shape, size, x.device, cubic=True):
        x = pil_resample.axis(x, indices, weights, vertical=vertical)
    return x.float()


def torch_bicubic_cuda(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """The antialiased bicubic `resize` of torchvision for uint8 `[B, C, H, W]` CPU tensors, bit-exact on CUDA.

    PyTorch filters uint8 images on the CPU as Pillow does, with int16 weights, the rows first; on CUDA in float32.
    """
    for vertical, n_in, n_out in ((False, x.shape[-1], size[1]), (True, x.shape[-2], size[0])):
        if n_in != n_out:
            taps = _cached_pil_taps(n_in, n_out, x.device, cubic=True, short=True)
            retain_for_cuda_graph(*taps)
            x = pil_resample.axis(x, *taps, vertical=vertical)
    return x
