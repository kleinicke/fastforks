"""A look for NaN in a model's outputs that costs no measurable time."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from fastforks._core.lazy import lazy

if TYPE_CHECKING:
    from collections.abc import Iterable

    import torch
else:
    torch = lazy("torch")

__all__ = ["NanCheck"]

_COPIED = 8 << 20  # values of a map summed on the CPU: PyTorch loads its GPU sum in 25 ms, a 1080p map is copied in 2


class NanCheck:
    """Warns once if a CUDA model's output holds NaN: half precision overflowed, or the input was unusual.

    Without it a NaN turns into a plausible result (no detections, one constant class). Calls 1, 2, 4, 8, ... are
    checked and wait for the GPU.
    """

    def __init__(self, ref: str, task: str) -> None:
        self.ref, self.task = ref, task
        self.calls = 0
        self.found = False

    def __call__(self, maps: Iterable[Any]) -> None:
        """Look at the output `maps` of one call; anything but float CUDA tensors is ignored."""
        self.calls += 1
        if self.calls & (self.calls - 1) or self.found:  # only powers of two
            return
        self.found = any(_has_nan(v) for v in maps if getattr(v, "is_cuda", False) and v.is_floating_point())
        if self.found:
            logging.getLogger(f"fastforks.{self.task}").warning(
                "%s: the output has NaN values, so the result is wrong for this input. Load the model with "
                "mode='portable', dtype='float32', and please report the input size and GPU",
                self.ref,
            )


def _has_nan(v: torch.Tensor) -> bool:
    total = (v.cpu() if v.numel() <= _COPIED else v).sum(dtype=torch.float32).item()
    return total != total  # noqa: PLR0124 - NaN
