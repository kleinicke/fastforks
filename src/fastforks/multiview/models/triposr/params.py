"""TripoSR's fixed sizes and load options (read without PyTorch: the MLX runner and the others)."""

from __future__ import annotations

from dataclasses import dataclass

RADIUS = 0.87  # fixed: upstream renderer radius (trained), the object fits in [-RADIUS, RADIUS]^3
SIZE = 512  # fixed: cond_image_size of the released config


@dataclass(frozen=True)
class Params:
    """Variant `params` and options.

    Attributes:
        resolution: Marching-cubes grid samples per axis (upstream `--mc-resolution`).
        threshold: Iso-level of the activated density (upstream `extract_mesh(threshold=25.0)`).
    """

    resolution: int = 256
    threshold: float = 25.0
