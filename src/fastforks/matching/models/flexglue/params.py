"""FlexGlue's parameters and constants (no PyTorch: the MLX runner imports this)."""

from __future__ import annotations

from dataclasses import dataclass

ALIKED_THRESHOLD = 0.2  # fixed: upstream ALIKED `detection_threshold` (LightGlue extractor default)
ALIKED_NMS = 2  # fixed: upstream ALIKED `nms_radius`
STRIDE = 8  # fixed: upstream `FlexGlue.stride`, descriptor input pixels per feature cell


@dataclass(frozen=True)
class Params:
    """Variant parameters and load options."""

    threshold: float  # confidence (geometric mean of both directions) a match needs (upstream 0.1)
    max_distance_px: float  # mean distance of both predictions to their keypoints, descriptor input pixels (3.0)
    max_keypoints: int  # ALIKED keypoints per image (upstream README 2048)
    long_side: int  # ALIKED's image: long side (LightGlue extractor resize 1024), aspect kept; 0 = input size
    size: int  # the descriptor's image: side of the square (upstream 512)
    cuda_graphs: bool  # replay the descriptor on repeated sizes in kernels mode
