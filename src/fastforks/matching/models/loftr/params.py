"""LoFTR options and sizes (torch-free: the MLX runner reads them too)."""

from dataclasses import dataclass

GRAY = (0.299, 0.587, 0.114)  # fixed: OpenCV's RGB -> gray weights (upstream reads the images with cv2 as grayscale)
DIVISOR = 8  # fixed: the coarse stride (upstream `df`)


@dataclass(frozen=True)
class Params:
    """Variant parameters and load options."""

    temp_bug_fix: bool  # the position encoding the weights were trained with (upstream issue #41)
    border_rm: int  # coarse cells removed at the border (upstream eval configs: outdoor 2, indoor 0)
    threshold: float  # coarse dual-softmax confidence (upstream 0.2)
    long_side: int  # longest side the images are matched at; 0 = the input size


def resized_size(h: int, w: int, long_side: int) -> tuple[int, int]:
    """Upstream `get_resized_wh` (longest side `long_side`, rounded) + `get_divisible_wh` (multiples of 8, cut down)."""
    if long_side > 0:
        s = long_side / max(h, w)
        h, w = round(h * s), round(w * s)
    return h // DIVISOR * DIVISOR, w // DIVISOR * DIVISOR
