"""alltracker `Params`, importable without PyTorch."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Params:
    """Card `[params]` and `[options]`."""

    encoder: Literal["convnext", "basic"]  # upstream Net() / Net(use_basicencoder=True, no_split=True) (tiny)
    height: int  # the network's frame size (upstream evaluation image_size)
    width: int
    iters: int  # refinement steps per window (upstream inference_iters)
