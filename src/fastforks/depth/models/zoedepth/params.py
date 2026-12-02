"""ZoeDepth parameters and the input geometry: torch-free (the MLX runner imports them)."""

from __future__ import annotations

import math
from dataclasses import dataclass

NET_SIZE = (384, 512)  # fixed: zoedepth_nk config img_size (h, w)
MULTIPLE = 32  # fixed: the BEiT-L/384 input multiple


@dataclass(frozen=True)
class Params:
    """Load options."""

    pad_input: bool  # upstream's reflect padding against border artefacts
    flip: bool  # average with the horizontally flipped pass


def pads(h: int, w: int) -> tuple[int, int]:
    """Upstream `_infer_with_pad_aug` padding (fh = fw = 3): rows, columns per side."""
    return int(math.sqrt(h / 2) * 3), int(math.sqrt(w / 2) * 3)


def network_size(width: int, height: int) -> tuple[int, int]:
    """`Resize(512, 384, keep_aspect_ratio=True, ensure_multiple_of=32, resize_method="minimal").get_size`: (w, h).

    A side that rounds to 0 (aspect ratio above ~32) is one multiple.
    """
    sh, sw = NET_SIZE[0] / height, NET_SIZE[1] / width
    s = sw if abs(1 - sw) < abs(1 - sh) else sh
    return (
        max(MULTIPLE, round(s * width / MULTIPLE) * MULTIPLE),
        max(MULTIPLE, round(s * height / MULTIPLE) * MULTIPLE),
    )
