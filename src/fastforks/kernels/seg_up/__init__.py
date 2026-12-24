"""Fused bilinear resize + argmax of segmentation scores (`seg_up.cu`; fp16 / fp32 scores, fp32 math).

`up_argmax_h` / `_f`: per-pixel class of the scores resized through one or two bilinear steps (PyTorch
`upsample_bilinear2d`, align_corners=False), without the full-resolution scores (tiles through shared memory).
`up_prune_h` + `up_argmax_ch`: the same labels from the few classes that can win at all.
`up_h` / `_f`: the resized scores themselves (float32 NCHW), with the same per-pixel math, so the labels-only call
equals the argmax of the logits call.
`up_add_h` / `up_add8_h` (via `up_add`): `relu?(base + resize(z))` in fp16 NHWC, the HRNet fuse-layer and SegFormer
decode-head term.
Used by `fastforks.shared.seginfer`.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from fastforks._core import kernels
from fastforks._core.kernels import cubin_library

if TYPE_CHECKING:
    from collections.abc import Sequence

# p: pointer, i: int32, l: int64 (must match the extern "C" kernels in seg_up.cu)
_SIG = "pp" + "i" * 11 + "llll"
SIGNATURES = {
    "up_argmax_h": _SIG,
    "up_argmax_f": _SIG,
    "up_argmax_ch": _SIG + "p",
    "up_prune_h": "pp" + "iiiii" + "lll",
    "up_h": _SIG,
    "up_f": _SIG,
    "up_add_h": "ppp" + "i" * 10,
    "up_add8_h": "ppp" + "i" * 10,
}

_KEPT, _RUN = 31, 8  # seg_up.cu: `PK` classes per source cell, `RUN` cells per warp
_V8 = 8  # channels per thread of up_add8_h
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)


def up_add(z: torch.Tensor, base: torch.Tensor, out: torch.Tensor, mid: tuple[int, int], *, relu: bool) -> None:
    """`out = relu?(base + resize(z))` for fp16 dense NHWC tensors (z resized to `mid`, then to the base size).

    `base` / `out` are `[B, H, W, C]`, z `[B, h, w, C]`, C even; one step if `mid` is H x W. 8 channels per thread
    when C % 8 == 0 and the tensors are 16-byte aligned. The caller checks dtypes, layouts and that the first step
    does not shrink.
    """
    b, hh, ww, c = base.shape
    h, w = z.shape[1:3]
    steps = 1 if tuple(mid) == (hh, ww) else 2
    wide = c % _V8 == 0 and all(t.data_ptr() % 16 == 0 for t in (z, base, out))
    args = (z, base, out, b, c, h, w, mid[0], mid[1], hh, ww, steps, int(relu))
    n = b * hh * ww * (c // (_V8 if wide else 2))
    load(base.device).launch("up_add8_h" if wide else "up_add_h", *kernels.linear(n), *args)


def resize(  # noqa: PLR0913 - the scores and the three sizes
    scores: torch.Tensor, out: torch.Tensor, mid: Sequence[int], part: Sequence[int], *, argmax: bool, prune: bool
) -> None:
    """`out` = the scores `[B, C, h, w]` (or their argmax) resized to `mid`, its first `part` then to `out`'s size.

    One step where `part` is that size. `prune`: first find the classes that can win in each source cell (fp16 scores
    with their classes in pairs, `has_pairs`), which pays where many output pixels share a cell.
    """
    b, c, h, w = scores.shape
    size = tuple(out.shape[-2:])
    steps = 1 if tuple(part) == size else 2
    lib, dt = load(scores.device), "h" if scores.dtype is torch.float16 else "f"
    args = (scores, out, b, c, h, w, *mid, *part, *size, steps, *scores.stride())
    pixels = kernels.linear(b * size[0] * size[1])
    if prune:
        cells = scores.new_empty((b * h * w, _KEPT + 1), dtype=torch.int16)
        sb, _, sy, sx = scores.stride()
        warps = kernels.linear(b * h * -(-w // _RUN) * 32)
        lib.launch("up_prune_h", *warps, scores, cells, b, c, h, w, steps, sb, sy, sx)
        lib.launch("up_argmax_ch", *pixels, *args, cells)
    elif argmax:  # a block of 256 threads per 32 x 8 output pixels
        lib.launch(f"up_argmax_{dt}", *kernels.linear(b * -(-size[0] // 8) * -(-size[1] // 32) * 256), *args)
    else:
        lib.launch(f"up_{dt}", *pixels, *args)


def has_pairs(scores: torch.Tensor) -> bool:
    """Whether the classes of fp16 scores lie next to each other in aligned pairs."""
    sb, sc, sy, sx = scores.stride()
    return scores.dtype is torch.float16 and sc == 1 and (sb | sy | sx) % 2 == 0 and scores.data_ptr() % 4 == 0
