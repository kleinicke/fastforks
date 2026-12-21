"""Forward SAM 3.1 session association and hot-start track confirmation."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

_NEW_SCORE = 0.65
_NEAR = 0.1
_STRONG = 0.5
_CORRECT_SCORE = 0.8
_CORRECT_PERIOD = 16
CONFIRM_FRAMES = 3
HOTSTART = 15
_REMOVE = 8


def session_queries(
    scores: torch.Tensor, queries: torch.Tensor, nms_keep: torch.Tensor, interior: torch.Tensor, *, initial: bool
) -> torch.Tensor:
    """Return post-NMS queries in release order, including high-scoring boundary births with no live tracks."""
    visible = nms_keep & interior
    full_keep = torch.zeros_like(scores, dtype=torch.bool)
    full_keep[queries] = visible
    order = full_keep.argsort(descending=True)
    if initial:
        # The release sorts by the boundary filter, then applies only the score threshold in its no-track branch.
        eligible = torch.zeros_like(full_keep)
        eligible[queries] = nms_keep & (scores[queries] >= _NEW_SCORE)
        return order[eligible[order]]
    return order[: int(visible.sum())]


@dataclass
class Assignment:
    """Pairwise matches, new detections, missed tracks and periodic correction requests."""

    births: torch.Tensor
    unmatched: torch.Tensor
    matches: torch.Tensor
    recondition: torch.Tensor


def assign(
    scores: torch.Tensor, det_masks: torch.Tensor, track_masks: torch.Tensor, track_scores: torch.Tensor, t: int
) -> Assignment:
    """Associate detections and tracks using intersection over the smaller foreground area."""
    detections, tracks = len(det_masks), len(track_masks)
    if not tracks or not detections:
        pairs = torch.zeros((detections, tracks), device=scores.device, dtype=torch.bool)
        return Assignment(scores >= _NEW_SCORE, (track_masks > 0).flatten(1).any(1), pairs, pairs)
    det = (det_masks > 0).flatten(1).float()
    trk = (track_masks > 0).flatten(1).float()
    # The upstream detector uses BF16 matmul inside autocast for integer foreground counts.
    intersection = (det @ trk.T).float()
    iom = intersection / torch.minimum(det.sum(1)[:, None], trk.sum(1)[None]).clamp_min(1)
    nearby = iom >= _NEAR
    strong = iom >= _STRONG
    unique = (strong.sum(0) <= 1)[None] & (strong.sum(1) <= 1)[:, None]
    recondition = (
        strong
        & unique
        & (scores >= _CORRECT_SCORE)[:, None]
        & (track_scores.flatten().sigmoid() > _CORRECT_SCORE)[None]
    )
    if t % _CORRECT_PERIOD:
        recondition.zero_()
    return Assignment(
        (scores >= _NEW_SCORE) & ~nearby.any(1), trk.bool().any(1) & ~strong.any(0), nearby & unique, recondition
    )


@dataclass
class Track:
    """Birth score and frame indices used to confirm or retire one object."""

    birth: int
    score: float
    consecutive: int = 1
    unmatched: int = 0
    confirmed: int | None = None
    removed: int | None = None
    occluded: int = -1


@dataclass
class TrackSet:
    """Track identities and accumulated counts of duplicate detections."""

    objects: dict[int, Track] = field(default_factory=dict)
    duplicate_frames: dict[tuple[int, int], int] = field(default_factory=dict)

    def update(self, frame: int, ids: list[int], matched: np.ndarray, unmatched: np.ndarray) -> None:
        """Advance confirmation and retirement using the current detector associations."""
        for i, tid in enumerate(ids):
            obj = self.objects[tid]
            has_match = bool(matched[:, i].any())
            obj.consecutive = obj.consecutive + 1 if has_match else 0
            obj.unmatched += int(unmatched[i])
            if obj.confirmed is None and obj.consecutive >= CONFIRM_FRAMES:
                obj.confirmed = frame
        for match in matched:
            group = sorted(ids[i] for i in np.flatnonzero(match))
            for j, later in enumerate(group):
                for earlier in group[:j]:
                    if self.objects[earlier].birth >= self.objects[later].birth:
                        continue
                    pair = (earlier, later)
                    n = self.duplicate_frames.get(pair, 0) + 1
                    self.duplicate_frames[pair] = n
                    obj = self.objects[later]
                    if n >= _REMOVE and obj.birth > frame - HOTSTART and obj.removed is None:
                        obj.removed = frame
        for tid in ids:
            obj = self.objects[tid]
            if obj.unmatched >= _REMOVE and obj.birth > frame - HOTSTART and obj.removed is None:
                obj.removed = frame

    def add(self, frame: int, scores: list[float]) -> list[int]:
        """Allocate stable, monotonically increasing IDs for new detections."""
        ids = []
        for score in scores:
            tid = len(self.objects)
            self.objects[tid] = Track(frame, score)
            ids.append(tid)
        return ids

    def keep(self, tid: int, frame: int, last: int) -> bool:
        """Check whether this object survives the confirmation window for a pending frame."""
        obj = self.objects[tid]
        return (
            obj.confirmed is not None
            and obj.confirmed <= min(last, frame + CONFIRM_FRAMES - 1)
            and (obj.removed is None or obj.removed > min(last, frame + HOTSTART - 1))
        )
