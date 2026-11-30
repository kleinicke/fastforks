"""Sapiens2 segmentation on Apple MLX (`fastforks.shared.mlx_sapiens2`): backbone and decode head, channels last."""

# ruff: noqa: ANN401 - the network's torch modules

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastforks._core.mlx import mx
from fastforks.shared import mlx_sapiens2 as core

from . import net as tnet

LAYOUT = "sapiens2-seg-v1"
SOURCES = (*core.SOURCES, Path(__file__), Path(tnet.__file__))


class Network:
    """The Sapiens2 network of one loaded model: normalised `[B, 3, H, W]` -> logits `[B, H, W, classes]`."""

    def __init__(self, net: Any, dtype: str, grid: tuple[int, int]) -> None:
        """The arrays of the torch `Sapiens2` (or its meta skeleton on a cache hit)."""
        dt = getattr(mx, dtype)
        self.backbone = core.Backbone(net.backbone, dt, grid)
        head = net.decode_head
        self.head = core.Head(head.deconvs, head.convs, head.conv_seg, dt)

    def __call__(self, x: mx.array) -> mx.array:
        """Logits in the run dtype (lazy), one image's decoder at a time."""
        f = self.backbone(x)
        return mx.stack([self.head(f[i]) for i in range(f.shape[0])])
