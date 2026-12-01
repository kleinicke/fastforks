"""BiRefNet options (torch-free: the MLX runner reads them too)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Variant `params`.

    Attributes:
        backbone: Swin size, `"swin_v1_l"` (BiRefNet) or `"swin_v1_t"` (BiRefNet_lite).
        size: Network input side (square).
    """

    backbone: str
    size: int
