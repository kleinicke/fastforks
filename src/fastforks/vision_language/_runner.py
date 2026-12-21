"""Interface for image-to-text models with reusable image features."""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING

from fastforks._core import runner as core

if TYPE_CHECKING:
    import torch


class Runner(core.Runner):
    """Call the vision encoder once per image and decode once per prompt."""

    identity: object
    uint8_input = True
    compiled_methods = ("vision",)

    @abc.abstractmethod
    def vision(self, pixels: torch.Tensor) -> torch.Tensor:
        """Return the projected image embeddings for preprocessed pixels."""

    @abc.abstractmethod
    def encode(self, image: torch.Tensor) -> torch.Tensor:
        """Encode one RGB image, [1,3,H,W] uint8 levels or float32 in [0,1]."""

    @abc.abstractmethod
    def __call__(
        self,
        features: torch.Tensor,
        size: tuple[int, int],
        prompt: str,
        beams: int,
        limit: int,
    ) -> tuple[torch.Tensor, str, dict[str, object]]:
        """Return token IDs, raw text and structured answers for one image (width, height)."""
