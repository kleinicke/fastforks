"""Sapiens2 pose's constants and parameters, torch-free (`model` holds the torch runners, `mlx` the MLX one)."""

from __future__ import annotations

from dataclasses import dataclass

from fastforks.segmentation.models.sapiens2.params import PATCH, Arch

__all__ = ["BLUR", "CHUNK", "CLIP", "PATCH", "STRIDE", "Params"]

CHUNK = 8  # fixed: people per network pass (bounds the decoder maps and heatmaps), not architecture
STRIDE = 4  # fixed: heatmaps at a quarter of the crop size
BLUR = 11  # fixed: UDPHeatmap blur_kernel_size (cv2.GaussianBlur, sigma 0 -> 0.3 * (11 / 2 - 1.5) + 0.8 = 2)
CLIP = (1e-3, 50.0)  # fixed: refine_keypoints_dark_udp clips the blurred heatmaps before the log


@dataclass(frozen=True)
class Params(Arch):
    """Card `[params]` + variant `params` + `[options]` (`num_classes`: keypoints)."""

    flip_test: bool  # average with the mirrored crop's (option; the reference's val_cfg)
