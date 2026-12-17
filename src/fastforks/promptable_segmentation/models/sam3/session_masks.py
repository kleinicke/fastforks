"""Bound the temporary 1152-pixel mask planes used by the multiplex memory encoder."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import torch
from torch.nn import functional as F

if TYPE_CHECKING:
    from .net.multiplex import MaskMemory


class SessionMasks(Protocol):
    """Supply a bucket's memory features and its per-object presence flags."""

    def encode(
        self,
        memory: MaskMemory,
        raw: torch.Tensor,
        slot_rows: list[int],
        flags: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode the specified object's logits in its assigned multiplex slot."""
        ...


_SIDE = 1152
_CHUNK = 8
MIN_RETAINED = 0.3


class MemoryMasks:
    """Apply the upstream 30% retention rule across groups, recomputing large planes on demand."""

    def __init__(self, low: torch.Tensor) -> None:
        """Compute each mask's retained foreground fraction across the full object set."""
        self.low = low
        self.high = self.resize(low) if len(low) <= _CHUNK else None
        self.suppress: torch.Tensor | None = None
        if len(low) == 1:
            return

        first = self.high if self.high is not None else self.resize(low[:_CHUNK])
        planes = first[:, 0]
        best, winner = planes.max(0)
        areas = [(planes > 0).sum((1, 2))]
        del first, planes
        for start in range(_CHUNK, len(low), _CHUNK):
            planes = self.resize(low[start : start + _CHUNK])[:, 0]
            values, index = planes.max(0)
            areas.append((planes > 0).sum((1, 2)))
            # Match argmax's first winner, including the first NaN in a pixel.
            take = (values > best) | (values.isnan() & ~best.isnan())
            best = torch.where(take, values, best)
            winner = torch.where(take, index + start, winner)

        # Only positive winning pixels contribute. Counting in eight-plane chunks
        # avoids allocating a full-resolution comparison for every tracked object.
        indices = torch.arange(len(low), device=low.device)
        retained = [((winner == group[:, None, None]) & (best > 0)).sum((1, 2)) for group in indices.split(_CHUNK)]
        self.suppress = torch.cat(retained) / torch.cat(areas).clamp_min(1) < MIN_RETAINED

    @staticmethod
    def resize(low: torch.Tensor) -> torch.Tensor:
        """Upsample logits to the memory encoder input grid."""
        return F.interpolate(low.float(), size=(_SIDE, _SIDE), mode="bilinear", align_corners=False)

    def select(self, rows: list[int]) -> torch.Tensor:
        """Return memory logits for the requested slots with low-retention masks suppressed."""
        high = self.high[rows] if self.high is not None else self.resize(self.low[rows])
        if self.suppress is None:
            return high
        return torch.where(self.suppress[rows, None, None, None], high.clamp(max=-10), high)

    def encode(
        self,
        memory: MaskMemory,
        raw: torch.Tensor,
        slot_rows: list[int],
        flags: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode this bucket through the portable mask-memory backbone."""
        positions = [slot for slot, row in enumerate(slot_rows) if row >= 0]
        rows = [slot_rows[slot] for slot in positions]
        width = len(slot_rows)
        high = self.select(rows)
        present = high.flatten(1).amax(1) > 0
        masks = high.sigmoid_().mul_(2).sub_(1)
        if positions != list(range(len(positions))):
            padded = masks.new_zeros((width, *masks.shape[1:]))
            padded[positions] = masks
            masks = padded
        return memory(raw, masks, width, flags), present
