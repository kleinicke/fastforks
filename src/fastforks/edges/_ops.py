"""The torch helpers of the edges runners: detect-size input, `safe_step`, resize back to the input size.

`edges._runner` re-exports them (imported on first use), so a torch-free run (`edges/models/*/mlx.py`) never loads
this module.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from fastforks.edges._runner import detect_size
from fastforks.kernels import cv_resample
from fastforks.shared.cv2_resize import cv2_resize

__all__ = ["safe_step", "to_detect", "to_detect_cuda", "to_detect_exact_cuda", "to_input"]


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


def _exact_area_levels(h: int, w: int, oh: int, ow: int) -> bool:
    """When the fused tap order cannot change rounding of integer input levels."""
    # At most four positive taps per axis. The exact weighted sum is an integer
    # divided by d. Odd d keeps it at least 1/(2*d) away from any rounding tie.
    # Up to ten float32 roundings along a tap path (two coefficients, two
    # products, six additions) give < 0.00016 absolute error at level 255.
    denominator = (h // math.gcd(h, oh)) * (w // math.gcd(w, ow))
    return oh <= h <= 3 * oh and ow <= w <= 3 * ow and denominator % 2 == 1 and denominator < 2048  # noqa: PLR2004


def to_detect_exact_cuda(image: torch.Tensor, resolution: int) -> torch.Tensor:
    """Accelerate shrinking while preserving the original PyTorch area reduction at possible half ties."""
    h, w = image.shape[-2:]
    if not image.is_cuda or resolution >= min(h, w) or not image.is_contiguous():
        return to_detect(image, resolution)
    oh, ow = detect_size(h, w, resolution)
    levels = cv_resample.image_levels(image)
    if _exact_area_levels(h, w, oh, ow):
        return cv_resample.resize(levels, oh, ow, "area")
    return cv2_resize(levels, oh, ow, "area")


def safe_step(x: torch.Tensor, step: int = 2) -> torch.Tensor:
    """controlnet_aux `safe_step` (`int(x * (step + 1)) / step`, x >= 0) with its 8-bit output's clip to 1."""
    return ((x * (step + 1)).floor() / step).clamp_(max=1)


def to_input(edges: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
    """`[B, h, w]` map at the detect size -> `[B, H, W]` at the image size (bilinear, OpenCV's `INTER_LINEAR`)."""
    if edges.shape[-2:] == image.shape[-2:]:
        return edges
    return F.interpolate(edges[:, None], image.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
