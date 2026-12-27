"""Detection + ByteTrack over a video clip: the shared first stage of the video pipelines (instances, poses, faces)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core import arrays
from fastforks._core.arrays import Outputs, is_tensor
from fastforks._core.errors import InputError
from fastforks._core.image import video_frames
from fastforks._core.lazy import lazy
from fastforks.detection._tracks import LOW_SCORE, ByteTracker, ObjectTracks
from fastforks.shared.frame_prefetch import prefetch, prefetch_tensors

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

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
        a: Any
        a, b = self.tracks, self.held  # the tracks' container: torch tensors or NumPy arrays
        cat: Any = torch.cat if is_tensor(a.ids) else np.concatenate
        labels = None if a.labels is None or b.labels is None else cat([a.labels, b.labels])
        return ObjectTracks(cat([a.ids, b.ids]), cat([a.boxes, b.boxes]), cat([a.scores, b.scores]), labels)


def input_device(model: Any) -> Any:  # noqa: ANN401 - a loaded model, or a stand-in with a `device`
    """Where `model`'s runner takes its inputs (`arrays.HOST` for an array runner): the device of a `Clip`."""
    return getattr(model, "_device", None) or model.device


def model_input(model: Any, x: Any) -> Any:  # noqa: ANN401 - `[B, 3, H, W]` frames, a tensor or an array
    """The frames `x` as `model` takes them: a tensor on its device, or (an array runner) a `[B, H, W, 3]` array."""
    if is_tensor(x):
        return x.to(model.device)
    if input_device(model) is arrays.HOST:
        return np.ascontiguousarray(x.transpose(0, 2, 3, 1))
    return arrays.to_torch(x).to(model.device)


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


def query(detector: Any, names: list[str] | None) -> tuple[list[str] | None, np.ndarray | None]:  # noqa: ANN401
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
    return None, np.array([have.index(n.lower()) for n in names], dtype=np.int64)


def clip_boxes(boxes: Any, size: tuple[int, int]) -> tuple[Any, Any]:  # noqa: ANN401 - torch or NumPy
    """Boxes clipped to an `(H, W)` image and the mask of those that keep an area (Kalman boxes leave the frame).

    Torch tensors or NumPy arrays; the results are of the same kind.
    """
    h, w = size
    b = boxes.clone() if is_tensor(boxes) else boxes.copy()
    b[:, 0::2] = b[:, 0::2].clip(0, w)
    b[:, 1::2] = b[:, 1::2].clip(0, h)
    return b, (b[:, 2] - b[:, 0] >= 1) & (b[:, 3] - b[:, 1] >= 1)


def _select_classes(det: Any, keep: np.ndarray) -> Any:  # noqa: ANN401 - a DetectionResult, torch or NumPy
    """The detections of the class ids `keep`."""
    if is_tensor(det.labels):
        return det[torch.isin(det.labels, torch.as_tensor(keep, device=det.labels.device))]
    return det[np.isin(det.labels, keep)]


def track_clip(  # noqa: PLR0913 - the clip, the detector and its query, the tracker
    clip: Clip,
    detector: Callable[..., Any],
    *,
    text: list[str] | None,
    keep: np.ndarray | None,
    score_threshold: float,
    hold: int,
    progress: Callable[[int], None] | None = None,
    outputs: Outputs = "torch",
    **tracker: float,
) -> list[FrameTracks]:
    """The `FrameTracks` of every frame (`iter_tracks`)."""
    out: list[FrameTracks] = []
    for _, tracks in iter_tracks(
        clip, detector, text=text, keep=keep, score_threshold=score_threshold, hold=hold, outputs=outputs, **tracker
    ):
        out += tracks
        if progress is not None:
            progress(len(out))
    return out


def iter_tracks(  # noqa: PLR0913 - the clip, the detector and its query, the tracker
    clip: Clip,
    detector: Callable[..., Any],
    *,
    text: list[str] | None,
    keep: np.ndarray | None,
    score_threshold: float,
    hold: int,
    outputs: Outputs = "torch",
    **tracker: float,
) -> Iterator[tuple[Any, list[FrameTracks]]]:
    """Detect in every frame (`BATCH` frames per call, down to ByteTrack's 0.1) and track.

    Yields each batch of frames `[B, 3, H, W]` as it was loaded, with one `FrameTracks` per frame.

    `score_threshold` is ByteTrack's `track_thresh`: detections above it start (from `+ 0.1`) and extend tracks,
    those between 0.1 and it only extend them. `keep`: class ids to keep (closed-vocabulary detectors). `outputs`:
    the container of the tracks.
    """
    bt = ByteTracker(track_thresh=score_threshold, **tracker)
    bt.outputs = outputs
    n = clip.shape[0]
    batches = [list(range(start, min(n, start + BATCH))) for start in range(0, n, BATCH)]

    def load(k: int) -> Any:  # noqa: ANN401 - a tensor, or an array runner's array
        return clip[batches[k]]

    # the next frames are read while these are tracked
    host = clip.device is arrays.HOST
    for batch in prefetch(load, len(batches)) if host else prefetch_tensors(load, len(batches), clip.device):
        x = batch
        if isinstance(x, np.ndarray):  # an array runner's frames `[B, 3, H, W]`: as a BHWC image batch
            x = np.ascontiguousarray(x.transpose(0, 2, 3, 1))
        out = []
        for det in detector(x, score_threshold=min(LOW_SCORE, score_threshold), text=text):
            tracks = bt.update(det if keep is None else _select_classes(det, keep))
            out.append(FrameTracks(tracks, bt.lost_tracks(hold)))  # hold 0: none
        yield batch, out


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
    if (isinstance(frames, np.ndarray) or is_tensor(frames)) and frames.ndim != 4:  # noqa: PLR2004
        msg = f"a frame batch must be [T, H, W, 3] or [T, 3, H, W], got shape {tuple(frames.shape)}"
        raise InputError(msg)
    return video_frames(frames)
