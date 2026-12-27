"""Sliding-window segmentation with a ViT and a linear head: the passes before and after the ViT (`slide_seg.cu`).

`patch_rows` resizes the image, cuts the windows, pads and normalises them; `labels` and `logits` go from the patch
scores of all windows to the image size: resize to the crop, mean of the overlapping windows, resize to the image (and
argmax).
As these steps are separable and linear, every output row and column has one short list of source tokens and weights,
tabulated here in float64.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch

from fastforks._core.kernels import cubin_library, current_stream
from fastforks._core.upload import device_tensor

if TYPE_CHECKING:
    from collections.abc import Sequence

STRUCTS = {"Maps": "pppppiiiiiiiiii", "Normalise": "ffffff"}
SIGNATURES = {
    "patches": "pppp" + "iiiiiiiii" + "l" + STRUCTS["Normalise"],
    "labels": "p" + STRUCTS["Maps"],
    "logits": "p" + STRUCTS["Maps"],
}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
_TILES = (32, 8), (16, 4), (4, 4), (2, 1), (1, 1)  # pixels per block: smaller where an image shrinks the patches
_SMEM = 32 * 1024  # fixed: shared memory of a block with which several run on an SM
_CLASSES = 2048  # `upsample`'s masks


class Windows(NamedTuple):
    """Windows of `crop` x `crop` at the starts `ys` x `xs` of the resized image `size`, in patches of `patch`."""

    size: tuple[int, int]
    ys: tuple[int, ...]
    xs: tuple[int, ...]
    crop: int
    patch: int

    @property
    def grid(self) -> int:
        """Patches per side of a crop, which is zero-padded to whole patches."""
        return -(-self.crop // self.patch)


def _bilinear(at: np.ndarray, out: int, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The two sources of the outputs `at` and the second's weight: `F.interpolate`'s bilinear `n` -> `out`."""
    src = np.clip((at + 0.5) * n / out - 0.5, 0, n - 1)
    lo = src.astype(np.int64)
    return lo, np.minimum(lo + 1, n - 1), src - lo


def _taps(n: int, size: int, starts: Sequence[int], win: Windows) -> np.ndarray:
    """`patches`' `Tap`s of every row (or column) of the padded crops at `starts`, of an image side `n` -> `size`."""
    side = win.grid * win.patch
    at = np.arange(side) - (side - win.crop) // 2
    lo, hi, w = _bilinear(np.clip(at, 0, win.crop - 1) + np.array(starts)[:, None], size, n)
    pad = np.broadcast_to((at < 0) | (at >= win.crop), lo.shape)
    out = np.zeros((*lo.shape, 4), np.int32)
    out[..., 0], out[..., 1] = np.where(pad, -1, lo), hi
    out[..., 2] = w.astype(np.float32).view(np.int32)
    return out


def _sources(n: int, size: int, starts: Sequence[int], win: Windows) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Window, patch and weight `[n, k]` of what makes up each of the `n` outputs along one axis."""
    lo, hi, w = _bilinear(np.arange(n), n, size)
    mid = np.stack((lo, hi), 1)  # of the resized image
    local = mid[..., None] - np.array(starts)
    inside = (local >= 0) & (local < win.crop)
    count = inside.sum(-1, keepdims=True)
    order = np.argsort(~inside, axis=-1, kind="stable")[..., : count.max()]  # the windows there, at most a few
    inside, local = np.take_along_axis(inside, order, -1), np.take_along_axis(local, order, -1)
    a, b, f = _bilinear(np.where(inside, local, 0), win.crop, win.grid)
    share = np.stack((1 - w, w), 1)[..., None] * inside / count
    weight = np.stack((share * (1 - f), share * f), -1).reshape(n, -1)
    window = np.broadcast_to(order[..., None], (*order.shape, 2)).reshape(n, -1)
    return window, np.stack((a, b), -1).reshape(n, -1), weight


def _tiles(offset: np.ndarray, weight: np.ndarray, tile: int) -> tuple[np.ndarray, np.ndarray]:
    """Per tile of outputs its distinct sources `[tiles, k]`, per output their weights `[n, k]`."""
    n, k = offset.shape
    best = np.take_along_axis(offset, weight.argmax(1, keepdims=True), 1)
    offset = np.where(weight > 0, offset, best)
    rows = np.minimum(np.arange(-(-n // tile) * tile), n - 1)  # the last tile repeats its last output
    flat = offset[rows].reshape(-1, tile * k)
    order = np.argsort(flat, axis=1, kind="stable")
    ranked = np.take_along_axis(flat, order, 1)
    slot = np.zeros_like(flat)
    slot[:, 1:] = np.cumsum(ranked[:, 1:] != ranked[:, :-1], 1)
    most = int(slot.max()) + 1
    lists = np.repeat(ranked[:, :1], most, 1)
    np.put_along_axis(lists, slot, ranked, 1)
    place = np.empty_like(slot)
    np.put_along_axis(place, order, slot, 1)
    place = place.reshape(-1, k)[:n]
    weights = np.bincount((np.arange(n)[:, None] * most + place).ravel(), weight.ravel(), n * most).reshape(n, most)
    return lists.astype(np.int32), weights.astype(np.float32)


class _Tables(NamedTuple):
    tensors: tuple[torch.Tensor, ...]  # sources of the tile columns and rows, weights of the columns and rows
    tile: tuple[int, int]
    smem: int


@functools.lru_cache(maxsize=8)
def _patch_tables(
    size: tuple[int, int], win: Windows, device: torch.device, _stream: int
) -> tuple[torch.Tensor, torch.Tensor]:
    y, x = (_taps(n, s, at, win) for n, s, at in zip(size, win.size, (win.ys, win.xs), strict=True))
    return device_tensor(x, device=device), device_tensor(y, device=device)


@functools.lru_cache(maxsize=8)
def _score_tables(  # noqa: PLR0913, PLR0917 - the shapes
    size: tuple[int, int], win: Windows, batch: int, tokens: int, stride: int, device: torch.device, _stream: int
) -> _Tables:
    (wy, py, fy), (wx, px, fx) = (
        _sources(n, s, at, win) for n, s, at in zip(size, win.size, (win.ys, win.xs), strict=True)
    )
    oy, ox = wy * len(win.xs) * batch * tokens + py * win.grid, wx * batch * tokens + px
    for tile in _TILES:
        x, y = _tiles(ox, fx, tile[0]), _tiles(oy, fy, tile[1])
        nx, ny = x[0].shape[1], y[0].shape[1]
        smem = (nx * ny * stride * 2) + 4 * (tile[0] * nx + tile[1] * ny + 1) + 64 + 8 * (stride // 64 + 1)
        if smem <= _SMEM or tile == _TILES[-1]:
            return _Tables(tuple(device_tensor(t, device=device) for t in (x[0], y[0], x[1], y[1])), tile, smem)
    raise AssertionError


def patch_rows(
    image: torch.Tensor, win: Windows, stride: int, *, mean: Sequence[float], std: Sequence[float]
) -> torch.Tensor:
    """`[windows * B, 1 + patches, stride]` fp16: per window a zero row, then the patches as `conv.weight.flatten(1)`.

    `image` `[B, 3, H, W]` RGB: float32 in 0..1 or uint8 levels. `stride` >= 3 patch^2: zeros behind each patch.
    """
    b, c, h, w = image.shape
    p, g = win.patch, win.grid
    if not (image.is_cuda and image.dtype in {torch.float32, torch.uint8} and c == 3 and stride >= 3 * p * p) or p % 2:  # noqa: PLR2004
        msg = f"slide_seg: expected a float32 or uint8 CUDA image [B, 3, H, W], got {image.dtype} {tuple(image.shape)}"
        raise ValueError(msg)
    image = image.contiguous()
    xs, ys = _patch_tables((h, w), win, image.device, current_stream())
    rows = image.new_empty((len(win.ys) * len(win.xs) * b, 1 + g * g, stride), dtype=torch.float16)
    levels = image.dtype is torch.uint8
    mul, add = [1 / (255 * s if levels else s) for s in std], [-m / s for m, s in zip(mean, std, strict=True)]
    total = rows.shape[0] * rows.shape[1] * 3 * p
    grid = (-(-total // 256), 1, 1)
    args = b, h, w, len(win.xs), g, g, p, stride, int(levels), total, *mul, *add
    load(image.device).launch("patches", grid, (256, 1, 1), image, rows, xs, ys, *args)
    return rows


def _launch(kind: str, out: torch.Tensor, scores: torch.Tensor, win: Windows, classes: int) -> None:
    n, tokens, stride = scores.shape
    b, size = out.shape[0], (out.shape[-2], out.shape[-1])
    windows, dtype = len(win.ys) * len(win.xs), scores.dtype
    fits = scores.is_cuda and dtype is torch.float16 and scores.is_contiguous() and not scores.data_ptr() % 16
    if not (fits and n == windows * b and tokens == 1 + win.grid**2 and classes <= min(stride, _CLASSES)) or stride % 8:
        msg = f"slide_seg: scores {dtype} {tuple(scores.shape)} of {windows} windows of {b} images, {classes} classes"
        raise ValueError(msg)
    t = _score_tables(size, win, b, tokens, stride, scores.device, current_stream())
    xo, yo, xw, yw = t.tensors
    tw, th = t.tile
    blocks = b * -(-size[0] // th) * -(-size[1] // tw)
    maps = scores[:, 1:], xo, yo, xw, yw, b, *size, xo.shape[1], yo.shape[1], tw, th, classes, stride, tokens
    load(scores.device).launch(kind, (blocks, 1, 1), (256, 1, 1), out, *maps, smem=t.smem)


def labels(scores: torch.Tensor, win: Windows, classes: int, batch: int, size: tuple[int, int]) -> torch.Tensor:
    """The argmax `[batch, *size]` (int64) of `logits`."""
    out = torch.empty((batch, *size), dtype=torch.int64, device=scores.device)
    _launch("labels", out, scores, win, classes)
    return out


def logits(scores: torch.Tensor, win: Windows, classes: int, batch: int, size: tuple[int, int]) -> torch.Tensor:
    """Float32 `[batch, classes, *size]` of the fp16 patch `scores` `[windows * batch, 1 + patches, stride]`.

    Row 0 of a window (its class token) and the columns from `classes` on are not read. The windows are ordered by row,
    column, image.
    """
    out = torch.empty((batch, classes, *size), dtype=torch.float32, device=scores.device)
    _launch("logits", out, scores, win, classes)
    return out
