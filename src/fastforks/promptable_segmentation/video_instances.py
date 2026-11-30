"""Text-prompted video instances: every object of the named classes, segmented in every frame with a stable id.

Steps: a detector finds the named classes in every frame (an open-vocabulary one such as Grounding DINO for any
text, a closed one for its own classes) -> ByteTrack links the boxes into tracks with ids -> SAM 2 segments each
track's box in its frame (one image encoding per frame, all boxes in one prompt call) -> one label map per frame,
the track id per pixel (smaller objects drawn over larger ones). A track the detector misses for up to `hold`
frames keeps its mask from its Kalman-predicted box. SAM 2's own video propagation is not used: it takes prompts on
the first frame only, so tracks that start later would each need another pass over the video.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from fastforks._core.errors import InputError
from fastforks._core.lazy import lazy
from fastforks._core.outputs import short_repr
from fastforks.detection._video import as_frames, clip_boxes, names_list, query, track_clip, track_rows

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    import numpy as np
    import torch

    from fastforks._core.image import ImageLike
    from fastforks.detection._api import DetectionModel
    from fastforks.detection._tracks import ObjectTracks
    from fastforks.promptable_segmentation._api import PromptableSegmentationModel
else:
    torch = lazy("torch")
__all__ = ["VideoInstances", "segment_instances"]


@dataclass(frozen=True)
class VideoInstances:
    """The tracked instances of a video (on the CPU).

    Attributes:
        labels: `[T, H, W]` label map per frame: the track id of each pixel, 0 for none. Its dtype is the smallest
            that holds every id: uint8 up to id 255 (1 byte per pixel: 2 GB for 1000 frames at 1080p), else int16,
            int32.
        tracks: One `ObjectTracks` per frame: the tracks segmented in it (ids, boxes in pixels, scores, labels into
            `class_names`), the detected ones first, then those held over missed detections (`held`).
        held: `[K_t]` bool per frame, parallel to `tracks[t]`: True for a track the detector missed in that frame
            (its box is the Kalman prediction).
        ids: `[N]` int64, every track id that has a mask in some frame, ascending.
        class_names: The class names the track `labels` index (an open-vocabulary detector: the text's names).
    """

    labels: torch.Tensor
    tracks: tuple[ObjectTracks, ...]
    held: tuple[torch.Tensor, ...]
    ids: torch.Tensor
    class_names: tuple[str, ...]

    __repr__ = short_repr

    def mask(self, track_id: int) -> torch.Tensor:
        """`[T, H, W]` bool mask of one track over the video (all False where it is not seen)."""
        return self.labels == track_id

    def to_list(self) -> list[list[dict[str, Any]]]:
        """One list per frame of `{id, box, score, class_name, held}` (pixels), e.g. for JSON."""
        return [
            [{**row, "held": bool(h)} for row, h in zip(track_rows(t, self.class_names), held.tolist(), strict=True)]
            for t, held in zip(self.tracks, self.held, strict=True)
        ]


def segment_instances(  # noqa: PLR0913 - the video, the prompt, the two models and the tracker
    frames: Sequence[ImageLike] | np.ndarray | torch.Tensor | str | Path,
    text: str | Sequence[str],
    *,
    detector: str | DetectionModel = "grounding-dino-tiny",
    segmenter: str | PromptableSegmentationModel = "sam2.1-hiera-tiny",
    score_threshold: float = 0.3,
    hold: int = 5,
    mode: Literal["auto", "portable", "kernels"] = "auto",
    device: str | torch.device | None = None,
    progress: Callable[[int, int], None] | None = None,
    **tracker: float,
) -> VideoInstances:
    """Segment and track every instance of the named classes through a video.

    ```python
    out = promptable_segmentation.segment_instances("clip/frames", "person, dog")
    out.labels  # [T, H, W] track id per pixel (0: none); uint8 up to id 255, else wider
    out.mask(3)  # [T, H, W] bool, track 3
    out.to_list()[10]  # frame 10: [{"id": 3, "box": [...], "score": 0.8, "class_name": "dog", "held": False}, ...]
    ```

    Args:
        frames: The frames in time order (paths, PIL, numpy HWC, torch CHW; one size), a `[T, H, W, 3]` /
            `[T, 3, H, W]` batch or a folder of images (natural order).
        text: The classes, comma-separated (`"person, dog"`) or a list. An open-vocabulary detector detects them;
            a closed one keeps only these of its classes.
        detector: Detection model id or a loaded `DetectionModel` (default Grounding DINO tiny, Apache-2.0).
        segmenter: SAM / SAM 2 model id or a loaded `PromptableSegmentationModel` (default SAM 2.1 tiny).
        score_threshold: Detection score that starts (from `+ 0.1`) and extends a track (ByteTrack `track_thresh`);
            lower detections down to 0.1 only extend existing tracks.
        hold: Frames a track the detector misses keeps its mask (from its predicted box); 0: only detected frames.
        mode: Backend of the models loaded from ids.
        device: Device of the models loaded from ids (default: the best available).
        progress: Called as `progress(done, total)` after each step: the frames detected, then each frame segmented
            (`total` is twice the frames). An exception raised in it stops the call.
        **tracker: Other `ByteTracker` settings (`match_thresh`, `track_buffer`, `frame_rate`).

    Returns:
        The `VideoInstances`.

    Raises:
        InputError: No class names, a name a closed-vocabulary detector does not know, `score_threshold` outside
            `(0, 1)`, a negative `hold`, or frames of different sizes.
    """
    from fastforks import detection  # noqa: PLC0415 - the task modules import this one
    from fastforks import promptable_segmentation as task  # noqa: PLC0415
    from fastforks.depth._api import Clip  # noqa: PLC0415 - the frame loader of `DepthModel.video`

    names = names_list(text)
    if names is None:
        msg = 'text: name the classes to segment, e.g. "person, dog"'
        raise InputError(msg)
    if not 0 < score_threshold < 1:
        msg = f"score_threshold must be in (0, 1), got {score_threshold}"
        raise InputError(msg)
    if hold < 0:
        msg = f"hold must be >= 0 frames, got {hold}"
        raise InputError(msg)
    det = detection.load(detector, mode=mode, device=device) if isinstance(detector, str) else detector
    sam = task.load(segmenter, mode=mode, device=device) if isinstance(segmenter, str) else segmenter
    text_query, keep = query(det, names)
    clip = Clip(as_frames(frames), det.device)
    t_count, (h, w) = clip.shape[0], clip.shape[-2:]
    step = (lambda done: progress(done, 2 * t_count)) if progress is not None else None
    per_frame = track_clip(
        clip, det, text=text_query, keep=keep, score_threshold=score_threshold, hold=hold, progress=step, **tracker
    )
    labels = torch.zeros(t_count, h, w, dtype=torch.uint8)  # widened when an id does not fit
    tracks, held = [], []
    for t, ft in enumerate(per_frame):
        both = ft.both()
        boxes, ok = clip_boxes(both.boxes, (h, w))
        flag = torch.arange(len(both)) >= len(ft.tracks)
        sel = ok.nonzero().flatten()
        tracks.append(_select(both, sel, boxes))
        held.append(flag[sel])
        if len(sel):
            image = clip[[t]][0].to(sam.device)
            masks = sam(image, input_boxes=boxes[sel].tolist(), multimask_output=False).masks[:, 0].cpu()
            labels = _fit(labels, int(both.ids[sel].max()))
            labels[t] = _paint(masks, both.ids[sel], boxes[sel], labels.dtype)
        if step is not None:
            step(t_count + t + 1)
    class_names = tuple(names) if text_query is not None else tuple(getattr(det, "class_names", ()))
    return VideoInstances(labels, tuple(tracks), tuple(held), _seen(labels), class_names)


def _select(t: ObjectTracks, sel: torch.Tensor, boxes: torch.Tensor) -> ObjectTracks:
    from fastforks.detection._tracks import ObjectTracks  # noqa: PLC0415 - typing import above

    return ObjectTracks(t.ids[sel], boxes[sel], t.scores[sel], None if t.labels is None else t.labels[sel])


def _fit(labels: torch.Tensor, top: int) -> torch.Tensor:
    """`labels`, widened to the smallest of uint8, int16, int32, int64 that holds the id `top`."""
    if top <= torch.iinfo(labels.dtype).max:
        return labels
    return labels.to(next(d for d in (torch.int16, torch.int32, torch.int64) if top <= torch.iinfo(d).max))


def _paint(masks: torch.Tensor, ids: torch.Tensor, boxes: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """`[H, W]` label map: each mask painted with its id, largest box first (smaller objects stay on top)."""
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    out = torch.zeros(masks.shape[-2:], dtype=dtype)
    for k in area.argsort(descending=True, stable=True).tolist():
        out[masks[k]] = int(ids[k])
    return out


def _seen(labels: torch.Tensor) -> torch.Tensor:
    ids = torch.unique(labels).to(torch.int64)
    return ids[ids != 0]
