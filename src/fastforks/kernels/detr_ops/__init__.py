"""Detection kernels: deformable cross-attention, the Pillow-exact bilinear input step, and detectron2's ROI pooling.

The attention in one pass (softmax, sampling locations, bilinear gather, sum), the input step in two, ROIAlign of all
boxes over the pyramid levels in one.
"""

from pathlib import Path
from typing import NamedTuple

import torch

from fastforks._core.kernels import cubin_library

MAX_LEVELS = 4
STRUCTS = {"Levels": "piiilllll" * MAX_LEVELS}  # by-value kernel parameter structs (checked by tests/test_kernels.py)
SIGNATURES = {
    "detr_deform": "pppppiiiiiilf" + STRUCTS["Levels"],
    "prepare_pass1": "ppppiiiiil",
    "prepare_pass2": "ppppiiiiiil",
    "roi_pool": "pppiiiiil" + STRUCTS["Levels"],
}
load = cubin_library(Path(__file__).with_name("manifest.toml"), SIGNATURES)
MAX_POINTS = 64  # per head, all levels


class Level(NamedTuple):
    """One memory map read in place: element (b, head, c, y, x) at `base[b*sb + head*sh + c*sc + y*sy + x*sx]`."""

    base: torch.Tensor  # its data pointer is the map's first element
    h: int
    w: int
    points: int
    sb: int
    sh: int
    sc: int
    sy: int
    sx: int


def _rows(t: torch.Tensor, b: int, q: int) -> int | None:
    """Row stride of a `[B, Q, k]` tensor whose rows are evenly spaced (`None` if not)."""
    row = t.stride(1) if q > 1 else t.stride(0)
    return None if t.stride(-1) != 1 or (b > 1 and t.stride(0) != q * row) else row


def _packed(levels: list[Level]) -> list[torch.Tensor | int]:
    """The arguments of the by-value `Levels` struct."""
    pad = [Level(levels[0].base, 0, 0, 0, 0, 0, 0, 0, 0)] * (MAX_LEVELS - len(levels))
    return [a for lv in (*levels, *pad) for a in lv]


def sample(  # noqa: PLR0913, PLR0917 - the attention's operands
    off: torch.Tensor,
    logits: torch.Tensor,
    ref: torch.Tensor,
    scale: torch.Tensor,
    levels: list[Level],
    offset_scale: float,
    heads: int,
    dh: int,
) -> torch.Tensor | None:
    """`[B, Q, heads * dh]` fp16, or None when an operand is not supported (the caller runs its PyTorch path).

    `off` `[B, Q, heads * n * 2]` raw sampling offsets, `logits` `[B, Q, heads * n]` raw attention weights (rows may
    be strided slices of one projection), `ref` `[B, Q, (1,) 4]` reference boxes (cx, cy, w, h), `scale` `[n]` the
    per-point offset scale; n = the levels' points summed.
    """
    b, q = off.shape[:2]
    n = sum(lv.points for lv in levels)
    tensors = (off, logits, ref, scale, *(lv.base for lv in levels))
    off_row, logit_row = _rows(off, b, q), _rows(logits, b, q)
    if not (
        off.is_cuda
        and all(t.dtype == torch.float16 and t.device == off.device for t in tensors)
        and 0 < len(levels) <= MAX_LEVELS
        and 0 < n <= MAX_POINTS
        and dh % 8 == 0
        and off_row is not None
        and logit_row is not None
        and off.shape[-1] == heads * n * 2
        and logits.shape[-1] == heads * n
        and ref.is_contiguous()
        and ref.numel() == b * q * 4
        and scale.is_contiguous()
        and scale.numel() == n
    ):
        return None
    out = off.new_empty((b, q, heads * dh))
    total = out.numel()
    if not total:
        return out
    args = _packed(levels)
    load(off.device).launch(
        "detr_deform",
        ((total + 2047) // 2048, 1, 1),  # 8 channels per thread
        (256, 1, 1),
        off,
        logits,
        ref,
        scale,
        out,
        off_row,
        logit_row,
        q,
        heads,
        dh,
        len(levels),
        total,
        offset_scale,
        *args,
    )
    return out


def prepare(image: torch.Tensor, passes: list[tuple[bool, torch.Tensor, torch.Tensor]]) -> torch.Tensor | None:
    """`round(image * 255)`, Pillow's two bilinear passes, `/ 255` as float16 channels-last; None if not supported.

    `image` float32 `[B, C, H, W]` contiguous on CUDA; `passes` both axes in Pillow's order: (vertical, source indices
    `[n_out, taps]` int64, coefficients int32), as `fastforks.shared.pil_resize.pil_passes`.
    """
    bchw = 4  # fixed: the image's rank
    if not (image.is_cuda and image.dtype == torch.float32 and image.dim() == bchw and image.is_contiguous()):
        return None
    if len(passes) != 2:  # noqa: PLR2004 - one pass per axis
        return None
    b, c, h, w = image.shape
    (v1, i1, k1), (_, i2, k2) = passes
    mh, mw = (i1.shape[0], w) if v1 else (h, i1.shape[0])
    mid = image.new_empty((b, c, mh, mw), dtype=torch.uint8)
    out_h, out_w = (mh, i2.shape[0]) if v1 else (i2.shape[0], mw)
    out = image.new_empty((b, out_h, out_w, c), dtype=torch.float16).permute(0, 3, 1, 2)  # channels-last
    n1, n2 = mid.numel(), out.numel()
    if not n2:
        return out
    lib = load(image.device)
    grid = ((n1 + 255) // 256, 1, 1)
    lib.launch("prepare_pass1", grid, (256, 1, 1), image, i1, k1, mid, h, w, *i1.shape, int(v1), n1)
    grid = ((n2 + 255) // 256, 1, 1)
    lib.launch("prepare_pass2", grid, (256, 1, 1), mid, i2, k2, out, mh, mw, *i2.shape, int(not v1), c, n2)
    return out


def roi_pool(
    maps: list[torch.Tensor], boxes: torch.Tensor, level: torch.Tensor, side: int, *, channels_last: bool
) -> torch.Tensor:
    """detectron2's `ROIPooler` (torchvision `roi_align`, aligned, `sampling_ratio` 0): `[R, C, side, side]` fp16.

    `maps`: up to 4 `[1, C, H, W]` fp16 channels-last maps of stride 4, 8, 16, 32, C a multiple of 8; `boxes` float32
    `[R, 4]` in image pixels; `level` int64 `[R]`, each box's index into `maps`; `channels_last`: of the output.
    """
    r, c = boxes.shape[0], maps[0].shape[1]
    mf = torch.channels_last if channels_last else torch.contiguous_format
    out = torch.empty((r, c, side, side), dtype=torch.float16, device=boxes.device, memory_format=mf)
    total = out.numel() // 8
    if not total:
        return out
    levels = [Level(f, *f.shape[2:], 0, 0, 0, 1, f.stride(2), f.stride(3)) for f in maps]
    load(boxes.device).launch(
        "roi_pool",
        ((total + 255) // 256, 1, 1),
        (256, 1, 1),
        boxes.contiguous(),
        level,
        out,
        c,
        side,
        *((1, side * c, c) if channels_last else (side * side, side, 1)),
        total,
        *_packed(levels),
    )
    return out
