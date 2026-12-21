"""LoMa's parameters and constants (no PyTorch: the MLX runner imports this)."""

from __future__ import annotations

from dataclasses import dataclass

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # fixed: DaD's `normalizer`
NMS_SIZE = 3  # fixed: upstream `DaD.Cfg.nms_size`
SUBPIXEL_TEMP = 0.5  # fixed: upstream `DaD.Cfg.subpixel_temp`
STRIDE = 8  # fixed: upstream `load_image` floors both sides to a multiple of 8


@dataclass(frozen=True)
class Params:
    """Variant parameters and load options."""

    dim: int  # matcher embedding width
    input_dim: int  # descriptor output width
    descriptor: str  # dedode_g, dedode_b or dedode_b_vgg11
    normalize_descriptor: bool
    heads: int  # attention heads (loma-b: 4)
    layers: int  # transformer layers (loma-b: 9)
    threshold: float  # match score (product of the two softmaxes) a match needs (upstream 0.1)
    long_side: int  # the detector's image: long side (upstream 1024), aspect kept
    size: int  # the descriptor's image: side of the square (upstream 784)
    cuda_graphs: bool  # allow replay of the fixed-size cached pair matcher
    max_keypoints: int  # keypoints per image (upstream default 2048; its benchmarks 4096)
