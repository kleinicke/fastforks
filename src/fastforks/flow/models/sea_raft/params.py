"""SEA-RAFT's load options (no PyTorch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Params:
    """Card `[params]` and `[options]`."""

    size: Literal["small", "medium"]  # upstream S (resnet18 encoders) / M (resnet34 encoders)
    iters: int  # flow updates after the initial regression (upstream `iters`; its "L" is M with 12)
    corr: Literal["auto", "volume", "window"]  # option: portable correlation lookups (`flow._raft.pyramid_lookup`)
    scale: Literal[0, -1]  # upstream config/eval `scale`: 0 = input resolution, -1 = half (its Spring checkpoints)
