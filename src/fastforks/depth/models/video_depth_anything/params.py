"""Video Depth Anything's window schedule, options and network size: torch-free (the MLX runner imports them)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fastforks._core.errors import InputError

if TYPE_CHECKING:
    from fastforks.depth._runner import Context

PATCH = 14  # fixed: the DINOv2 ViT-S/14 patch size of the checkpoints
INFER_LEN = 32  # fixed: upstream video_depth.py "infer settings, do not change" (the trained window)
OVERLAP = 10  # fixed: upstream infer settings
KEYFRAMES = (0, 12, 24, 25, 26, 27, 28, 29, 30, 31)  # fixed: upstream infer settings
INTERP_LEN = 8  # fixed: upstream infer settings
STEP = INFER_LEN - OVERLAP
ALIGN = OVERLAP - INTERP_LEN  # frames 0 and 1 of a window: keyframes 0 and 12 of the previous one
MAX_RATIO = 1.78  # fixed: upstream: "process video with ratio smaller than 16:9 due to memory limitation"


@dataclass(frozen=True)
class Params:
    """Variant `params` + load options."""

    arch: str  # "vits"
    short_side: int  # lower bound of both resized sides (upstream input_size)
    metric: bool  # metric depth (no scale + shift alignment between windows)


def network_size(h: int, w: int, short_side: int) -> tuple[int, int]:
    """Upstream `infer_video_depth` resize for `h x w` frames (16:9 cap, then lower bound, multiples of 14)."""
    ratio = max(h, w) / min(h, w)
    if ratio > MAX_RATIO:
        short_side = round(int(short_side * 1.777 / ratio) / PATCH) * PATCH
    if short_side < PATCH:  # upstream's cap leaves no pixels: it fails in the resize
        msg = f"{h}x{w} frames are too thin for the video model (aspect ratio {ratio:.0f}); crop or pad them"
        raise InputError(msg)
    s = max(short_side / h, short_side / w)

    def multiple(x: float) -> int:
        y = round(x / PATCH) * PATCH
        return y if y >= short_side else math.ceil(x / PATCH) * PATCH

    return multiple(s * h), multiple(s * w)


def _key(ctx: Context) -> str:
    return "depth" if ctx.params.metric else "inverse_depth"
