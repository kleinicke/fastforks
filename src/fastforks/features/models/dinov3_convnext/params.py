"""DINOv3 ConvNeXt sizes and variant params (torch-free)."""

from __future__ import annotations

from dataclasses import dataclass

SIZES = {  # depths, hidden_sizes (config.json)
    "tiny": ((3, 3, 9, 3), (96, 192, 384, 768)),
    "small": ((3, 3, 27, 3), (96, 192, 384, 768)),
    "base": ((3, 3, 27, 3), (128, 256, 512, 1024)),
    "large": ((3, 3, 27, 3), (192, 384, 768, 1536)),
}


@dataclass(frozen=True)
class Params:
    """Variant `params`."""

    arch: str  # "tiny", "small", "base" or "large"
