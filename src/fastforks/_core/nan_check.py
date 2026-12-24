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


class NanCheck:
    """Warns once if a CUDA model's output holds NaN: half precision overflowed, or the input was unusual.

    Without it a NaN turns into a plausible result (no detections, one constant class). Calls 1, 2, 4, 8, ... are
    checked: the first one waits for its answer, the answer of a later one is read by the calls after it.
    """

    def __init__(self, ref: str, task: str) -> None:
        self.ref, self.task = ref, task
        self.calls = 0
        self.found = False
        self.pending: tuple[torch.cuda.Event, torch.Tensor] | None = None

    def __call__(self, maps: Iterable[Any]) -> None:
        """Look at the output `maps` of one call; anything but float CUDA tensors is ignored."""
        self.calls += 1
        if self.pending is not None and self.pending[0].query():
            self._read()
        if self.calls & (self.calls - 1) or self.found or self.pending is not None:  # only powers of two
            return
        sums = [v.sum(dtype=torch.float32) for v in maps if getattr(v, "is_cuda", False) and v.is_floating_point()]
        if not sums:
            return
        host = torch.empty((), pin_memory=True).copy_(torch.stack(sums).sum(), non_blocking=True)
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(sums[0].device))
        self.pending = event, host
        if self.calls == 1:
            event.synchronize()
            self._read()

    def _read(self) -> None:
        assert self.pending is not None  # noqa: S101 - checked by the caller
        value, self.pending = self.pending[1].item(), None
        if value != value:  # noqa: PLR0124 - NaN
            self.found = True
            logging.getLogger(f"fastforks.{self.task}").warning(
                "%s: the output has NaN values, so the result is wrong for this input. Load the model with "
                "mode='portable', dtype='float32', and please report the input size and GPU",
                self.ref,
            )
