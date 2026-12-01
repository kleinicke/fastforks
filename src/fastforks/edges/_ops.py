"""The torch helpers of the edges runners: detect-size input, `safe_step`, resize back to the input size.

`edges._runner` re-exports them (imported on first use), so a torch-free run (`edges/models/*/mlx.py`) never loads
this module.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from fastforks.edges._runner import detect_size
from fastforks.kernels import cv_resample
from fastforks.shared.cv2_resize import cv2_resize

__all__ = ["safe_step", "to_detect", "to_detect_cuda", "to_input"]


def to_detect(image: torch.Tensor, resolution: int) -> torch.Tensor:
    """`[B, 3, H, W]` in `[0, 1]` -> uint8 levels (0..255, float32) at the detect size, as controlnet_aux.

    OpenCV's `INTER_AREA` when shrinking (exact), `INTER_CUBIC` when enlarging (upstream: `INTER_LANCZOS4`).
    """
    h, w = image.shape[-2:]
    size = detect_size(h, w, resolution)
    levels = (image * 255).round_().clamp_(0, 255)
    if size == (h, w):
        return levels
    return cv2_resize(levels, *size, "cubic" if resolution > min(h, w) else "area")


def to_detect_cuda(image: torch.Tensor, resolution: int) -> torch.Tensor:
    """The CUDA detector input, using the portable coefficient tables and rounding rules."""
    h, w = image.shape[-2:]
    size = detect_size(h, w, resolution)
    levels = cv_resample.image_levels(image)
    if size == (h, w):
        return levels
    return cv_resample.resize(levels, *size, "cubic" if resolution > min(h, w) else "area")


def safe_step(x: torch.Tensor, step: int = 2) -> torch.Tensor:
    """controlnet_aux `safe_step` (`int(x * (step + 1)) / step`, x >= 0) with its 8-bit output's clip to 1."""
    return ((x * (step + 1)).floor() / step).clamp_(max=1)


def to_input(edges: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
    """`[B, h, w]` map at the detect size -> `[B, H, W]` at the image size (bilinear, OpenCV's `INTER_LINEAR`)."""
    if edges.shape[-2:] == image.shape[-2:]:
        return edges
    return F.interpolate(edges[:, None], image.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
