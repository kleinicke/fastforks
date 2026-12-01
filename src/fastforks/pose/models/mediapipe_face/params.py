"""MediaPipe landmarker options (card `[options]`): no PyTorch."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Params"]


@dataclass(frozen=True)
class Params:
    """Card `[options]`."""

    score_threshold: float  # option: minimum detector score
    presence_threshold: float  # option: minimum landmark-network presence score
