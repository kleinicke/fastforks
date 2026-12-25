"""Text-prompted video instances: every object of the named classes, segmented in every frame with a stable id.

Steps: a detector finds the named classes in every frame (an open-vocabulary one such as Grounding DINO for any
text, a closed one for its own classes) -> ByteTrack links the boxes into tracks with ids -> SAM 2 segments each
track's box in its frame (one image encoding per frame, all boxes in one prompt call) -> one label map per frame,
the track id per pixel (smaller objects drawn over larger ones). A track the detector misses for up to `hold`
frames keeps its mask from its Kalman-predicted box. SAM 2's own video propagation is not used: it takes prompts on
the first frame only, so tracks that start later would each need another pass over the video.

The bookkeeping is NumPy; the result is converted to torch tensors at the end unless the outputs are NumPy
(`fastforks.set_outputs("numpy")`), so with MLX models from a warm conversion cache the whole call imports no PyTorch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from fastforks._core import arrays
from fastforks._core.errors import InputError
from fastforks._core.lazy import lazy
from fastforks._core.outputs import short_repr
from fastforks.detection._video import as_frames, clip_boxes, input_device, iter_tracks, names_list, query, track_rows

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import torch

    from fastforks._core.image import VideoLike
    from fastforks.detection._api import DetectionModel
    from fastforks.detection._tracks import ObjectTracks
    from fastforks.promptable_segmentation._api import PromptableSegmentationModel
else:
    torch = lazy("torch")
__all__ = ["VideoInstances", "segment_instances"]


@dataclass(frozen=True)
class VideoInstances:
    """The tracked instances of a video (on the CPU; NumPy arrays instead of tensors with `set_outputs("numpy")`).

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

    labels: torch.Tensor | np.ndarray
    tracks: tuple[ObjectTracks, ...]
    held: tuple[torch.Tensor | np.ndarray, ...]
    ids: torch.Tensor | np.ndarray
    class_names: tuple[str, ...]

    __repr__ = short_repr

    def mask(self, track_id: int) -> torch.Tensor | np.ndarray:
        """`[T, H, W]` bool mask of one track over the video (all False where it is not seen)."""
        return self.labels == track_id

    def to_list(self) -> list[list[dict[str, Any]]]:
        """One list per frame of `{id, box, score, class_name, held}` (pixels), e.g. for JSON."""
        return [
            [{**row, "held": bool(h)} for row, h in zip(track_rows(t, self.class_names), held.tolist(), strict=True)]
            for t, held in zip(self.tracks, self.held, strict=True)
        ]


def segment_instances(  # noqa: PLR0913 - the video, the prompt, the two models and the tracker
    frames: VideoLike,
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
        progress: Called as `progress(done, total)` after each step: a batch of frames detected, or one of them
            segmented (`total` is twice the frames). An exception raised in it stops the call.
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
    clip = Clip(as_frames(frames), input_device(det))
    t_count, (h, w) = clip.shape[0], clip.shape[-2:]
    outputs = arrays.get_outputs()
    labels = np.zeros((t_count, h, w), dtype=np.uint8)  # widened when an id does not fit
    tracks, held = [], []
    detected = 0

    def step() -> None:
        if progress is not None:
            progress(detected + len(tracks), 2 * t_count)

    for batch, per_frame in iter_tracks(
        clip,
        det,
        text=text_query,
        keep=keep,
        score_threshold=score_threshold,
        hold=hold,
        outputs="numpy",
        **tracker,
    ):
        detected += len(per_frame)
        step()
        for frame, ft in zip(batch, per_frame, strict=True):
            both: Any = ft.both()  # NumPy: the tracks were asked for as arrays
            boxes, ok = clip_boxes(both.boxes, (h, w))
            flag = np.arange(len(both)) >= len(ft.tracks)
            sel = ok.nonzero()[0]
            if len(sel):
                masks = _masks(sam, frame, boxes[sel].tolist())
                labels = _fit(labels, int(both.ids[sel].max()))
                labels[len(tracks)] = arrays.to_numpy(_paint(masks, both.ids[sel], boxes[sel], labels.dtype))
            tracks.append(_select(both, sel, boxes))
            held.append(flag[sel])
            step()
    class_names = tuple(names) if text_query is not None else tuple(getattr(det, "class_names", ()))
    result = VideoInstances(labels, tuple(tracks), tuple(held), _seen(labels), class_names)
    return result if outputs == "numpy" else _as_tensors(result)


def _masks(sam: Any, frame: Any, boxes: list[list[float]]) -> Any:  # noqa: ANN401 - see the callers
    """`[K, H, W]` bool masks of the box prompts in one frame (`frame` is `[3, H, W]` float32 in `[0, 1]`)."""
    # a tensor goes to the segmenter's device; an array runner's NumPy frame is HWC
    image = frame.to(sam.device) if arrays.is_tensor(frame) else np.ascontiguousarray(frame.transpose(1, 2, 0))
    return sam(image, input_boxes=boxes, multimask_output=False).masks[:, 0]


def _as_tensors(r: VideoInstances) -> VideoInstances:
    """`r` (NumPy arrays) with torch tensors, as the CPU result of a torch run."""
    from fastforks.detection._tracks import ObjectTracks  # noqa: PLC0415 - typing import above

    def t(x: Any) -> torch.Tensor:  # noqa: ANN401 - the NumPy arrays above
        return torch.from_numpy(x)

    tracks = tuple(
        ObjectTracks(t(k.ids), t(k.boxes), t(k.scores), None if k.labels is None else t(k.labels)) for k in r.tracks
    )
    return VideoInstances(t(r.labels), tracks, tuple(t(h) for h in r.held), t(r.ids), r.class_names)


def _select(t: Any, sel: np.ndarray, boxes: np.ndarray) -> ObjectTracks:  # noqa: ANN401 - NumPy `ObjectTracks`
    from fastforks.detection._tracks import ObjectTracks  # noqa: PLC0415 - typing import above

    return ObjectTracks(t.ids[sel], boxes[sel], t.scores[sel], None if t.labels is None else t.labels[sel])


def _fit(labels: np.ndarray, top: int) -> np.ndarray:
    """`labels`, widened to the smallest of uint8, int16, int32, int64 that holds the id `top`."""
    if top <= np.iinfo(labels.dtype).max:
        return labels
    return labels.astype(next(d for d in (np.int16, np.int32, np.int64) if top <= np.iinfo(d).max))


def _paint(masks: Any, ids: np.ndarray, boxes: np.ndarray, dtype: np.dtype) -> Any:  # noqa: ANN401 - as `masks`
    """`[H, W]` label map: each mask painted with its id, largest box first (smaller objects stay on top).

    Tensors are painted on their device: one map to copy instead of every mask.
    """
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    tensor, shape = arrays.is_tensor(masks), tuple(masks.shape[-2:])
    out: Any = masks.new_zeros(shape, dtype=getattr(torch, dtype.name)) if tensor else np.zeros(shape, dtype)
    for k in np.argsort(-area, kind="stable").tolist():
        if tensor:
            out.masked_fill_(masks[k], int(ids[k]))
        else:
            out[masks[k]] = int(ids[k])
    return out


def _seen(labels: np.ndarray) -> np.ndarray:
    ids = np.unique(labels).astype(np.int64)
    return ids[ids != 0]
