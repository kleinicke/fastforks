"""RF-DETR Keypoint's constants and card parameters (no torch: the MLX runner reads them)."""

from __future__ import annotations

from dataclasses import dataclass

from fastforks.shared.rfdetr.build import Arch

__all__ = ["MEAN", "PERSON", "STD", "TRACE_ALPHA", "Params"]

MEAN = (0.485, 0.456, 0.406)  # fixed: upstream ImageNet RGB normalization
STD = (0.229, 0.224, 0.225)  # fixed: upstream ImageNet RGB normalization
PERSON = 1  # fixed: checkpoint schema [background, COCO person]
TRACE_ALPHA = 0.2  # fixed: `trace_alpha`, the share of the localization uncertainty in the score


@dataclass(frozen=True)
class Params(Arch):
    """Card architecture plus the public confidence threshold."""

    score_threshold: float
