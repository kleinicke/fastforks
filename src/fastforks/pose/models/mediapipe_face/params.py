"""MediaPipe landmarker options (card `[options]`): no PyTorch."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["FaceParams", "Params"]


@dataclass(frozen=True)
class Params:
    """Card `[options]`."""

    score_threshold: float  # option: minimum detector score
    presence_threshold: float  # option: minimum landmark-network presence score


@dataclass(frozen=True)
class FaceParams(Params):
    """Card `[options]` of the face model."""

    blendshapes: bool  # option: also compute the 52 expression scores
