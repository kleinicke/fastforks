"""LightGlue's parameters and constants (no PyTorch: the MLX runner imports this)."""

from __future__ import annotations

from dataclasses import dataclass

DISK_NMS = 5  # fixed: upstream DISK extractor `nms_window_size`
DISK_PAD = 16  # fixed: the U-Net's stride (`DISK.forward`'s `pad_if_not_divisible`)
ALIKED_NMS = 2  # fixed: upstream ALIKED `nms_radius`


@dataclass(frozen=True)
class Params:
    """Variant parameters and load options."""

    extractor: str  # "aliked" (aliked-n16) or "disk" (depth)
    detection_threshold: float  # upstream extractor default (ALIKED 0.2, DISK 0.0)
    max_keypoints: int  # per image
    long_side: int  # longest side the features are detected at; 0 = the input size
    cuda_graphs: bool  # kernels, ALIKED: replay the feature extractor from a CUDA graph per input size
    pack_pairs: bool = True  # PyTorch match_pairs: share transformer calls across pairs
