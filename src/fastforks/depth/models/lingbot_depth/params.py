"""LingBot-Depth parameters: torch-free (the MLX runner imports them)."""

from __future__ import annotations

from dataclasses import dataclass

PATCH = 14  # fixed: the DINOv2 ViT-*/14 patch


@dataclass(frozen=True)
class Params:
    """Variant `params` + load options."""

    exp_output: bool  # the head predicts log depth (`-dc`), else metres
    resolution_level: int  # 0-9: 1200-3600 ViT tokens
