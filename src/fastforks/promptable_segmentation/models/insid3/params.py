"""INSID3's per-variant parameters and constants (no torch: shared by the torch and the MLX runners)."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["PREFIX", "Params"]

PREFIX = 5  # fixed: DINOv3 cls + 4 register tokens in front of the patch grid


@dataclass(frozen=True)
class Params:
    """Variant `params`."""

    encoder: str  # fastforks.features DINOv3 id
    image_size: int  # square network input (upstream 1024)
    svd_components: int  # positional subspace size (upstream 500)
    tau: float  # clustering similarity threshold (upstream 0.6)
    merge_threshold: float  # cluster aggregation threshold (upstream 0.2)
