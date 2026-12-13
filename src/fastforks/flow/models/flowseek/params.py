"""FlowSeek's load options and architecture (no PyTorch: the MLX runner imports it)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Params:
    """Card `[options]`."""

    iters: int  # flow updates after the initial regression (upstream `iters`; its "S" is T with 12)
    corr: Literal["auto", "volume", "window"]  # option: portable correlation lookups (`flow._raft.pyramid_lookup`)
