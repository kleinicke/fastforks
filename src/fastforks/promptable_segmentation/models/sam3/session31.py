"""Forward SAM 3.1 text-prompted video with dynamic object IDs and delayed confirmation."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

from .net.multiplex import DIM
from .params import MASK
from .session_output import PendingFrame
from .session_policy import CONFIRM_FRAMES, HOTSTART, TrackSet, assign, session_queries
from .session_tracking import Group, add_objects, suppress_occluded

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from .model import _Sam3


@dataclass
class Propagated:
    """The live object predictions in group and slot order."""

    ids: list[int]
    low: torch.Tensor
    ptr: torch.Tensor
    scores: torch.Tensor


@dataclass
class Updates:
    """Query indices and corresponding object rows for births and detector corrections."""

    births: list[int]
    birth_rows: torch.Tensor
    corrected: list[int]
    selected: torch.Tensor


class ForwardSession:
    """The tracker history and association state of one forward text-video request."""

    def __init__(self, runner: _Sam3, size: tuple[int, int], length: int, max_objects: int) -> None:
        """Initialize per-request state against the loaded tracker and detector."""
        self.runner = runner
        self.size = size
        self.length = length
        self.max_objects = max_objects
        self.groups: list[Group] = []
        self.tracks = TrackSet()

    def _propagate(self, t: int, levels: list[torch.Tensor]) -> Propagated:
        raw = levels[-1]
        ids = [tid for group in self.groups for tid in group.ids]
        if not ids:
            return Propagated(ids, raw.new_empty((0, 1, MASK, MASK)), raw.new_empty((0, DIM)), raw.new_empty((0, 1)))
        image = raw.flatten(2).transpose(1, 2)
        high_res = self.tracker.decoder_high_res(levels)
        if len(self.groups) == 1:
            return Propagated(ids, *self.groups[0].decode(self.tracker, image, high_res, t, self.length))
        decoded = [group.decode(self.tracker, image, high_res, t, self.length) for group in self.groups]
        low, ptr, obj = (torch.cat(column) for column in zip(*decoded, strict=True))
        return Propagated(ids, low, ptr, obj)

    def _associate(self, t: int, scores: torch.Tensor, masks: torch.Tensor, prior: Propagated) -> Updates:
        assignment = assign(scores, masks, prior.low[:, 0], prior.scores, t)
        self.tracks.update(t, prior.ids, assignment.matches.cpu().numpy(), assignment.unmatched.cpu().numpy())
        birth_rows = assignment.births.nonzero().flatten()
        # The release allocates new IDs before applying this frame's track removals.
        capacity = max(0, self.max_objects - len(prior.ids))
        if not capacity:
            birth_rows = birth_rows[:0]
        elif len(birth_rows) > capacity:
            # Match the release's NumPy tie order when multiple detections compete for the last slots.
            order = np.argsort(scores[birth_rows].float().cpu().numpy())[::-1][:capacity].copy()
            birth_rows = birth_rows[torch.from_numpy(order).to(scores.device)]
        births = self.tracks.add(t, scores[birth_rows].tolist())
        add_objects(self.groups, t, births)
        correction = assignment.recondition.nonzero()
        return Updates(births, birth_rows, correction[:, 1].tolist(), torch.cat((correction[:, 0], birth_rows)))

    def _seed(self, trunk: torch.Tensor, masks: torch.Tensor, prior: Propagated, update: Updates) -> None:
        if not len(update.selected):
            return
        selected = masks[update.selected, None]
        with torch.autocast(trunk.device.type, enabled=False):
            neck = self.runner._track_levels(trunk, self.interactive, coarse_only=True)  # noqa: SLF001
        high = F.interpolate(selected.float(), (1152, 1152), mode="bilinear", align_corners=False)
        seed, pointers, _ = self.tracker._initial(neck, None, None, high > 0, self.size)  # noqa: SLF001
        n = len(update.corrected)
        if n:
            old = prior.low[update.corrected]
            prior.low[update.corrected] = torch.where((old > 0) == (selected[:n] > 0), old, selected[:n])
            prior.ptr[update.corrected] = pointers[:n]
        prior.low = torch.cat((prior.low, seed[n:]))
        prior.ptr = torch.cat((prior.ptr, pointers[n:]))

    def _remember(self, t: int, raw: torch.Tensor, prior: Propagated, update: Updates, index: dict[int, int]) -> None:
        if len(prior.low) and t + 1 < self.length:
            high = self.runner.session_memory(prior.low)
            conditioned = {prior.ids[i] for i in update.corrected} | set(update.births)
            for group in self.groups:
                ids = group.ids
                rows = [index[tid] for tid in ids]
                flags = [i for i, tid in enumerate(ids) if tid in conditioned]
                group.store(self.tracker, t, raw, high, group_rows=rows, pointers=prior.ptr[rows], corrected=flags)
        removed = {tid for tid in prior.ids if self.tracks.objects[tid].removed is not None}
        if removed:
            for group in self.groups:
                group.prune(removed)
            self.groups[:] = [group for group in self.groups if group.slots]

    def step(self, t: int, trunk: torch.Tensor, scores: torch.Tensor, masks: torch.Tensor) -> PendingFrame:
        """Advance the live groups and save this frame's packed masks until confirmation."""
        if not self.groups and (not len(scores) or self.length - t < CONFIRM_FRAMES):
            return PendingFrame.empty(self.size)
        with torch.autocast(trunk.device.type, enabled=False):
            self.tracker, self.interactive, propagation = self.runner._multiplex_tracker()  # noqa: SLF001
            levels = self.runner._track_levels(trunk, propagation, coarse_only=not self.groups)  # noqa: SLF001
        prior = self._propagate(t, levels)
        update = self._associate(t, scores, masks, prior)
        self._seed(trunk, masks, prior, update)
        count = len(prior.ids)
        if count:
            prior.low[:count] = suppress_occluded(prior.low[:count], prior.ids, self.tracks, t)
        index = {tid: i for i, tid in enumerate(prior.ids + update.births)}
        self._remember(t, levels[-1], prior, update, index)
        if update.births:
            prior.low[count:] = masks[update.birth_rows, None]
        visible = sorted(tid for tid in index if self.tracks.objects[tid].removed is None)
        if not visible:
            return PendingFrame.empty(self.size)
        rows = [index[tid] for tid in visible]
        rank = torch.cat((prior.scores.flatten().float().sigmoid(), scores[update.birth_rows]))
        return PendingFrame(
            np.asarray(visible, dtype=np.int64),
            np.asarray([self.tracks.objects[i].score for i in visible], dtype=np.float32),
            rank[rows].cpu().numpy(),
            self.runner.session_masks(prior.low[rows], self.size),
            self.size,
        )


def concept_video(  # noqa: PLR0913 - inputs, session capacity and known frame count
    runner: _Sam3, trunks: Iterable[torch.Tensor], size: tuple[int, int], length: int, text: str, *, max_objects: int
) -> Iterator[dict[str, torch.Tensor]]:
    """Run the SAM 3.1 text detector and multiplex tracker once per input frame."""
    session = ForwardSession(runner, size, length, max_objects)
    device = runner.ctx.device
    amp = runner.multiplex_bf16
    waiting: deque[tuple[int, PendingFrame]] = deque()
    for t, trunk in enumerate(trunks):
        with torch.autocast(device.type, enabled=False):
            det = runner.session_detect(trunk, text)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            scores, queries, boxes, masks = det["scores"], det["queries"], det["boxes"], det["pred_masks"]
            if len(queries):
                keep = runner.session_nms(scores[queries][None], masks[None], 0.4, 0.1, iom=True, presorted=True)[0]
                centers = (boxes[:, :2] + boxes[:, 2:]) * 0.5
                interior = ((centers > 0.025) & (centers < 0.975)).all(-1)  # noqa: PLR2004 - upstream boundary
                selected = session_queries(scores, queries, keep, interior, initial=not session.groups)
                slots = torch.empty_like(scores, dtype=torch.long)
                slots[queries] = torch.arange(len(queries), device=scores.device)
                frame = session.step(t, trunk, scores[selected], masks[slots[selected]])
            else:
                frame = session.step(t, trunk, scores[:0], masks)
            waiting.append((t, frame))
        while waiting and (t + 1 == length or len(waiting) >= HOTSTART):
            frame_idx, pending = waiting.popleft()
            keep_ids = np.asarray([session.tracks.keep(int(i), frame_idx, length - 1) for i in pending.ids], dtype=bool)
            yield pending.resolve(keep_ids)
