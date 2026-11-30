"""Sapiens2 pose on Apple MLX (`fastforks.shared.mlx_sapiens2`): backbone and heatmap head, channels last."""

# ruff: noqa: ANN401 - the network's torch modules

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastforks._core.mlx import mx
from fastforks.shared import mlx_sapiens2 as core

from . import net as tnet

LAYOUT = "sapiens2-pose-v1"
SOURCES = (*core.SOURCES, Path(__file__), Path(tnet.__file__))


class Network:
    """The Sapiens2 pose network of one loaded model: normalised crops `[B, 3, H, W]` -> heatmaps `[B, H/4, W/4, K]`."""

    def __init__(self, net: Any, dtype: str, grid: tuple[int, int]) -> None:
        """The arrays of the torch `Sapiens2Pose` (or its meta skeleton on a cache hit)."""
        dt = getattr(mx, dtype)
        self.backbone = core.Backbone(net.backbone, dt, grid)
        head = net.decode_head
        self.head = core.Head(head.deconvs, head.convs, head.conv_pose, dt)

    def __call__(self, x: mx.array) -> mx.array:
        """Heatmaps in the run dtype (lazy), one crop's decoder at a time."""
        f = self.backbone(x)
        return mx.stack([self.head(f[i]) for i in range(f.shape[0])])
