"""Detection + ByteTrack over a video clip: the shared first stage of the video pipelines (instances, poses, faces)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.errors import InputError
from fastforks._core.lazy import lazy
from fastforks.detection._tracks import LOW_SCORE, ByteTracker, ObjectTracks

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import torch

    from fastforks.depth._api import Clip
else:
    torch = lazy("torch")
BATCH = 8  # frames per detector / pose call


@dataclass(frozen=True)
class FrameTracks:
    """The tracks of one frame: `tracks` seen in it, `held` the lost ones (missed for at most `hold` frames)."""

    tracks: ObjectTracks
    held: ObjectTracks

    def both(self) -> ObjectTracks:
        """The seen and the held tracks in one `ObjectTracks` (seen first)."""
        a, b = self.tracks, self.held
        labels = None if a.labels is None or b.labels is None else torch.cat([a.labels, b.labels])
        return ObjectTracks(
            torch.cat([a.ids, b.ids]), torch.cat([a.boxes, b.boxes]), torch.cat([a.scores, b.scores]), labels
        )


def names_list(text: str | Sequence[str] | None) -> list[str] | None:
    """Class names from a comma-separated string or a list (None / empty: None)."""
    if text is None:
        return None
    items = text.split(",") if isinstance(text, str) else list(text)
    if not all(isinstance(t, str) for t in items):
        msg = f"class names must be strings, got {items!r:.80}"
        raise InputError(msg)
    names = [t.strip() for t in items if t.strip()]
    return names or None


def query(detector: Any, names: list[str] | None) -> tuple[list[str] | None, torch.Tensor | None]:  # noqa: ANN401
    """How to ask `detector` for `names`: `text` for an open-vocabulary model, else the class ids to keep (None: all).

    Raises:
        InputError: A name the closed-vocabulary model does not know (case is ignored).
    """
    if names is None:
        return None, None
    if getattr(detector, "open_vocabulary", False):
        return names, None
    have = [str(c).lower() for c in getattr(detector, "class_names", ())]
    unknown = [n for n in names if n.lower() not in have]
    if unknown:
        known = ", ".join(have[:12]) + (" ..." if len(have) > 12 else "")  # noqa: PLR2004
        msg = (
            f"{detector.model if hasattr(detector, 'model') else 'the detector'} does not know {unknown} (it knows:"
            f" {known}); use an open-vocabulary detector (grounding-dino-tiny, owlv2-b16) for other classes"
        )
        raise InputError(msg)
    return None, torch.tensor([have.index(n.lower()) for n in names], dtype=torch.int64)


def clip_boxes(boxes: torch.Tensor, size: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Boxes clipped to an `(H, W)` image and the mask of those that keep an area (Kalman boxes leave the frame)."""
    h, w = size
    b = boxes.clone()
    b[:, 0::2] = b[:, 0::2].clamp(0, w)
    b[:, 1::2] = b[:, 1::2].clamp(0, h)
    return b, (b[:, 2] - b[:, 0] >= 1) & (b[:, 3] - b[:, 1] >= 1)


def track_clip(  # noqa: PLR0913 - the clip, the detector and its query, the tracker
    clip: Clip,
    detector: Callable[..., Any],
    *,
    text: list[str] | None,
    keep: torch.Tensor | None,
    score_threshold: float,
    hold: int,
    progress: Callable[[int], None] | None = None,
    **tracker: float,
) -> list[FrameTracks]:
    """Detect in every frame (`BATCH` frames per call, down to ByteTrack's 0.1) and track; one `FrameTracks` each.

    `score_threshold` is ByteTrack's `track_thresh`: detections above it start (from `+ 0.1`) and extend tracks,
    those between 0.1 and it only extend them. `keep`: class ids to keep (closed-vocabulary detectors).
    """
    bt = ByteTracker(track_thresh=score_threshold, **tracker)
    out: list[FrameTracks] = []
    n = clip.shape[0]
    for start in range(0, n, BATCH):
        ids = list(range(start, min(n, start + BATCH)))
        found = detector(clip[ids], score_threshold=min(LOW_SCORE, score_threshold), text=text)
        for det in found:
            d = det if keep is None else det[torch.isin(det.labels, keep.to(det.labels.device))]
            tracks = bt.update(d)
            out.append(FrameTracks(tracks, bt.lost_tracks(hold)))  # hold 0: none
        if progress is not None:
            progress(len(out))
    return out


def track_rows(t: ObjectTracks, class_names: Sequence[str]) -> list[dict[str, Any]]:
    """JSON rows of one frame's tracks: `id`, `box`, `score` and (with labels) `class_name`."""
    rows = []
    for k in range(len(t)):
        row: dict[str, Any] = {"id": int(t.ids[k]), "box": [float(v) for v in t.boxes[k]], "score": float(t.scores[k])}
        if t.labels is not None and 0 <= int(t.labels[k]) < len(class_names):
            row["class_name"] = class_names[int(t.labels[k])]
        rows.append(row)
    return rows


def as_frames(frames: Any) -> Any:  # noqa: ANN401 - see the pipelines' `frames`
    """A video's frames as an indexable sequence: a folder's images (natural order), a list or a `[T, ...]` batch."""
    from fastforks.multiview._video import _frames  # noqa: PLC0415 - the frame loader of the video pipelines

    if isinstance(frames, np.ndarray | torch.Tensor) and frames.ndim != 4:  # noqa: PLR2004
        msg = f"a frame batch must be [T, H, W, 3] or [T, 3, H, W], got shape {tuple(frames.shape)}"
        raise InputError(msg)
    return _frames(frames)
