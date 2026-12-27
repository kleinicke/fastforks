"""The sizes of the GNM Prediction networks: the torch-free part."""

from __future__ import annotations

from dataclasses import dataclass

LANDMARKS = 729  # fixed: architecture (vertices of the GNM head the landmark networks were trained on)
PADDING = 1.2  # fixed: metadata.json `expansion_factor` 0.2 (crop side / longer side of the face box)
PRESCALE = 2.0  # fixed: upstream shrinks the image to this many times the crop's resolution before sampling it
SIGMA = 0.5  # fixed: architecture (the variance head's unit: half the crop)
EPS = 1e-6  # fixed: architecture (LayerNorm eps)
IDENTITY, EXPRESSION, JOINTS = 253, 383, 4  # fixed: GNM head v4.0
VERTICES = 17821  # fixed: GNM head v4.0
FOCAL_UNIT = 0.002  # fixed: architecture (the depth head predicts inverse depth for fx * 0.002)
DEFAULT_FOV = 60.0  # fixed: upstream `PinholeIntrinsics.from_image_sizes` (degrees, over the image diagonal)


@dataclass(frozen=True)
class Params:
    """Card variant `params`."""

    head: str  # "landmarks" (GLR: 2D) | "mesh" (GMR: GNM parameters)
    encoder: str  # "vitl" (ViT-L/14) | "conv" (inverted bottlenecks and two transformer blocks)
    size: int  # side of the square network input
    dim: int  # token width
    heads: int  # attention heads of the decoder
    queries: int  # learned tokens read from the image tokens first
    hidden: int  # MLP width of the decoder
    layers: int  # decoder layers after the first
