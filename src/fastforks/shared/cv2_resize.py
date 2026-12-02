"""OpenCV's `cv2.resize` (`INTER_CUBIC`, `INTER_AREA`) on the device, for upstreams that preprocess with OpenCV.

Upstreams (DA3: uint8, Prompt Depth Anything: float32) resize on the CPU with OpenCV; this reproduces it on any
device as two separable tap gathers with OpenCV's weights:

- `INTER_CUBIC`: Keys kernel a = -0.75, replicated borders
- `INTER_AREA` (shrinking): OpenCV's `computeResizeAreaTab` box-overlap weights

Horizontal pass first, rounded once at the end; cubic in float64 (float32 on MPS), area in float32 as OpenCV.
The floating-point cubic path matches OpenCV up to rounding ties. OpenCV builds that use 11-bit fixed point for
uint8 cubic can differ from the floating-point result by one level on several percent of the pixels.

Eager cubic off MPS is PyTorch's bicubic `interpolate` in float64: the same kernel (Keys, a = -0.75), source
coordinates and clamped borders in one pass instead of two gathers of `[..., n_out, 4]` float64 products
(1024 x 1024 -> 1280 x 1280 on an RTX 5060 Ti: 4.4 -> 1.6 ms). Its sums differ from the taps' by float64 rounding:
the same levels on every pixel of the tested sizes, float images within a float32 ulp.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from fastforks.shared.cv2_resize_np import Kind, area_taps, cubic_taps

if TYPE_CHECKING:
    from collections.abc import Callable

_CACHE_SIZE = 64


class _memo:  # noqa: N801
    """A bounded dict cache (`functools.lru_cache` makes torch.compile warn that it ignores the wrapper)."""

    def __init__(self, fn: Callable[..., Any]) -> None:
        self.raw = fn  # uncached, for torch.compile
        self._cache: dict[tuple[Any, ...], Any] = {}

    def __call__(self, *key: Any) -> Any:  # noqa: ANN401
        if key not in self._cache:
            if len(self._cache) >= _CACHE_SIZE:
                self._cache.clear()
            self._cache[key] = self.raw(*key)
        return self._cache[key]


@_memo
def _cubic(n_in: int, n_out: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Source indices `[n_out, 4]` (int64) and float64 weights of OpenCV's INTER_CUBIC along one axis."""
    idx, wts = cubic_taps.__wrapped__(n_in, n_out)  # `_memo` caches; the lru_cache wrapper warns under compile
    return torch.from_numpy(idx), torch.from_numpy(wts)


@_memo
def _area(n_in: int, n_out: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Source indices `[n_out, T]` (int64) and float32 weights of OpenCV's INTER_AREA (shrinking) along one axis."""
    idx, wts = area_taps.__wrapped__(n_in, n_out)
    return torch.from_numpy(idx), torch.from_numpy(wts)


@_memo
def _on_device(kind: Kind, n_in: int, n_out: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
    """The tables of `kind` on `device` (weights in `dtype`), uploaded once: a pageable upload per call syncs."""
    idx, wts = (_cubic if kind == "cubic" else _area)(n_in, n_out)
    return idx.to(device), wts.to(device, dtype)


def _gather(x: torch.Tensor, idx: torch.Tensor, wts: torch.Tensor) -> torch.Tensor:
    """Resample the last axis of `x`: `out[..., o] = sum_k x[..., idx[o, k]] * wts[o, k]`."""
    samples = x[..., idx.to(x.device)]
    weights = wts.to(x.device, x.dtype)
    if (
        sys.platform == "linux"
        and x.is_cuda
        and not torch.compiler.is_compiling()
        and torch.cuda.get_allocator_backend() == "native"
    ):
        # Advanced indexing owns its output. The async allocator can reserve more memory end to end with this reuse.
        return samples.mul_(weights).sum(-1)
    return (samples * weights).sum(-1)


def _separable(
    x: torch.Tensor, horizontal: tuple[torch.Tensor, ...], vertical: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    """The horizontal taps, then the vertical ones."""
    return _gather(_gather(x, *horizontal).transpose(-1, -2), *vertical).transpose(-1, -2)


def cv2_resize(x: torch.Tensor, h: int, w: int, kind: Kind, *, levels: bool = True) -> torch.Tensor:
    """`cv2.resize` of `[B, C, H, W]` to `h x w`; float32.

    `levels`: `x` holds uint8 levels (any dtype, values 0..255), rounded and clamped as OpenCV's uint8 path; else a
    float32 image, resized without rounding as OpenCV's float path. `kind` applies to both axes, as OpenCV's flag does.
    """
    dtype = torch.float64 if kind == "cubic" else torch.float32
    if x.device.type == "mps":  # no float64 there; 4 taps of levels <= 255 differ by ~1e-5, only exact ties round apart
        dtype = torch.float32
    if torch.compiler.is_compiling():  # dynamo cannot trace through the cache; the graph holds the tables anyway
        taps = (_cubic if kind == "cubic" else _area).raw
        v = _separable(x.to(dtype), taps(x.shape[-1], w), taps(x.shape[-2], h))
    elif kind == "cubic" and dtype == torch.float64:
        v = F.interpolate(x.to(dtype), size=(h, w), mode="bicubic", align_corners=False)
    else:
        tables = (_on_device(kind, n, m, x.device, dtype) for n, m in ((x.shape[-1], w), (x.shape[-2], h)))
        v = _separable(x.to(dtype), *tables)
    if not levels:
        return v.float()
    if kind == "area" and x.shape[-1] % w == 0 and x.shape[-2] % h == 0:  # OpenCV's integer-factor path: ties round up
        return v.add_(0.5).floor_().clamp_(0, 255).float()
    return v.round_().clamp_(0, 255).float()
