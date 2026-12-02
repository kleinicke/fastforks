"""DeDoDe's parameters and constants (no PyTorch: the MLX runner imports this)."""

from __future__ import annotations

from dataclasses import dataclass

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # fixed: upstream's `normalizer`
INV_TEMP = 20.0  # fixed: upstream README / demos


@dataclass(frozen=True)
class Params:
    """Variant parameters and load options."""

    descriptor: str  # "B" (VGG19) or "G" (VGG19 + frozen DINOv2 ViT-L/14)
    threshold: float  # dual-softmax probability a match needs (upstream demos 0.01)
    size: int  # side of the square the images are resized to (upstream 784)
    max_keypoints: int  # keypoints per image (upstream demos 10000)
