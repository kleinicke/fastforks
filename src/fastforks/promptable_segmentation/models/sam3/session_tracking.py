"""Forward propagation of dynamic SAM 3.1 mask-prompted states."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from fastforks.promptable_segmentation.models.sam3.net.multiplex import SLOTS
from fastforks.promptable_segmentation.models.sam3.video import MAX_PTRS, NUM_MASKMEM

if TYPE_CHECKING:
    from .session_masks import SessionMasks
    from .session_policy import TrackSet
    from .video31 import MultiplexTracker

_SlotLayout = tuple[int, list[int], torch.Tensor, torch.Tensor]

_OCCLUSION_IOU = 0.7


@dataclass
class Group:
    """One jointly conditioned set of sixteen-slot multiplex buckets."""

    first_frame: int
    # Removed slots remain unavailable for new births, preserving learned slot identities.
    slots: list[int | None] = field(default_factory=list)
    spatial: dict[int, torch.Tensor] = field(default_factory=dict)
    images: dict[int, torch.Tensor] = field(default_factory=dict)
    pointers: dict[int, torch.Tensor] = field(default_factory=dict)

    _cached: tuple[MultiplexTracker, tuple[int | None, ...], _SlotLayout] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    @property
    def ids(self) -> list[int]:
        """Live IDs in decoder output order."""
        return [tid for tid in self.slots if tid is not None]

    @property
    def available(self) -> int:
        """Unused padding slots available for newly detected objects."""
        return -len(self.slots) % SLOTS

    def prune(self, removed: set[int]) -> None:
        """Invalidate retired slots and release each empty bucket from every saved frame."""
        if not removed.intersection(self.ids):
            return
        slots = [None if tid in removed else tid for tid in self.slots]
        buckets = [slots[start : start + SLOTS] for start in range(0, len(slots), SLOTS)]
        keep = [i for i, bucket in enumerate(buckets) if any(tid is not None for tid in bucket)]
        self.slots = [tid for i in keep for tid in buckets[i]]
        if keep and len(keep) < len(buckets):
            # Histories are already fused within a bucket. Object positions inside it stay fixed.
            for history in (self.spatial, self.pointers):
                for frame, value in history.items():
                    history[frame] = value[keep]

    def _layout(self, tracker: MultiplexTracker) -> _SlotLayout:
        key = tuple(self.slots)
        if self._cached is not None and self._cached[0] is tracker and self._cached[1] == key:
            return self._cached[2]
        count = len(key)
        width, _, valid, embeddings = tracker._slot_layout(count, mask_prompt=True)  # noqa: SLF001 - shared multiplex tracker primitive
        rows = [i for i, tid in enumerate(self.slots) if tid is not None]
        if len(rows) < count:
            valid.view(-1)[[i for i, tid in enumerate(self.slots) if tid is None]] = False
            embeddings = torch.where(valid, tracker.m.output_valid_embed, tracker.m.output_invalid_embed)
        layout = (width, rows, valid, embeddings)
        self._cached = (tracker, key, layout)
        return layout

    def decode(
        self, tracker: MultiplexTracker, image: torch.Tensor, high_res: list[torch.Tensor], t: int, length: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Propagate the live slots against their saved spatial memories and pointers."""
        width, rows, _, embeddings = self._layout(tracker)
        features = tracker._condition(image, t - self.first_frame, length, self.spatial, self.images, self.pointers)  # noqa: SLF001 - shared multiplex tracker primitive
        output = tracker._decode(features, high_res, embeddings, width, len(self.slots))  # noqa: SLF001 - shared multiplex tracker primitive
        if len(rows) == len(self.slots):
            return output
        low, ptr, obj = output
        return low[rows], ptr[rows], obj[rows]

    def store(  # noqa: PLR0913 - tracker, raw frame and per-object memory inputs
        self,
        tracker: MultiplexTracker,
        t: int,
        raw: torch.Tensor,
        memory_masks: SessionMasks,
        *,
        group_rows: list[int],
        pointers: torch.Tensor,
        corrected: list[int],
    ) -> None:
        """Save the bounded frame and pointer histories, using each object's original slot."""
        width, rows, valid, _ = self._layout(tracker)
        flags = torch.zeros_like(valid)
        if corrected:
            flags.view(-1)[[rows[i] for i in corrected]] = True
        absent = torch.ones_like(valid)
        memories = []
        # Feed one 16-slot bucket at a time, keeping high-resolution storage independent of capacity.
        for bucket in range(len(valid)):
            first = bucket * SLOTS
            ordinals = [i for i, row in enumerate(rows) if first <= row < first + SLOTS]
            positions = [rows[i] - first for i in ordinals]
            slot_rows = [-1] * width
            for slot, i in zip(positions, ordinals, strict=True):
                slot_rows[slot] = group_rows[i]
            condition = flags[bucket : bucket + 1] if corrected else None
            memory, present = memory_masks.encode(tracker.m.maskmem_backbone, raw, slot_rows, condition)
            absent[bucket, positions, 0] = ~present
            memories.append(memory)
        features = memories[0] if len(memories) == 1 else torch.cat(memories)
        age = t - self.first_frame
        memory, image, pointers = tracker._history_tensors(features, absent, raw.flatten(2).transpose(1, 2), pointers)  # noqa: SLF001 - shared multiplex tracker primitive
        self.spatial[age], self.images[age] = memory, image
        ptr = pointers.new_zeros(len(valid) * SLOTS, pointers.shape[-1])
        ptr[rows] = pointers
        self.pointers[age] = ptr.unflatten(0, (len(valid), SLOTS))
        if age >= NUM_MASKMEM:
            del self.spatial[age - NUM_MASKMEM + 1], self.images[age - NUM_MASKMEM + 1]
        if age >= MAX_PTRS:
            del self.pointers[age - MAX_PTRS + 1]


def add_objects(groups: list[Group], t: int, ids: list[int]) -> None:
    """Append births to the smallest state with enough free slots, or open a new state."""
    if ids:
        with_room = [g for g in groups if g.available >= len(ids)]
        if with_room:
            min(with_room, key=lambda group: group.available).slots.extend(ids)
        else:
            groups.append(Group(t, list(ids)))


def suppress_occluded(low: torch.Tensor, ids: list[int], tracks: TrackSet, t: int) -> torch.Tensor:
    """Suppress a less recently visible track when two propagated masks overlap."""
    if not ids:
        return low
    fg = (low[:, 0] > 0).flatten(1).float()
    seen = fg.any(1)
    if len(ids) > 1:
        intersection = (fg @ fg.T).float()
        area = fg.sum(1)
        iou = intersection / (area[:, None] + area[None] - intersection).clamp_min(1)
        ages = torch.tensor(
            [tracks.objects[oid].occluded if tracks.objects[oid].removed is None else 100000 for oid in ids],
            device=low.device,
        )
        suppressed = ((iou >= _OCCLUSION_IOU) & (ages[:, None] > ages[None]) & (ages[None] >= 0)).any(1)
        low = torch.where(suppressed[:, None, None, None], -10.0, low)
        seen = seen & ~suppressed
    for oid in (ids[i] for i in (~seen).nonzero().flatten().tolist()):
        tracks.objects[oid].occluded = t
    return low
