"""Anonymisation: blur or pixelate the faces (and optionally the whole people) of photos or a video.

Steps: a face detector (RetinaFace, MIT; YuNet, BSD-3) per image -> each face box widened by `margin` -> the region
scaled down to `blocks` cells across its shorter side and back up (bilinear: blur; nearest: pixelate), blended in
through a feathered ellipse. `people`: a detection model with instance masks (RF-DETR Seg) whose "person" masks are
treated the same way, slightly dilated. `video=True` tracks the faces (ByteTrack) and keeps covering a face the
detector misses for up to `hold` frames at its predicted box, so a face seen once does not flash up in single
frames. A face the detector never finds stays visible: there is no guarantee (recall: docs/usage.md).
Licence plates are not covered (no plate detector in fastforks yet).

With an array runner as face model (MLX) the frames, the blending and the results are NumPy
(`fastforks.shared.torch_cpu_np` holds PyTorch's CPU area / bilinear / nearest resizes and max-pool bit for bit), so no
PyTorch is imported; the result holds NumPy arrays with `set_outputs("numpy")`, tensors otherwise.
Torch models keep the torch path.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from fastforks._core import arrays
from fastforks._core.errors import InputError
from fastforks._core.lazy import lazy
from fastforks._core.outputs import short_repr
from fastforks.detection._tracks import LOW_SCORE, NEW_TRACK_MARGIN, ByteTracker, box_iou
from fastforks.detection._video import BATCH, as_frames, clip_boxes, input_device, model_input, query
from fastforks.shared.torch_cpu_np import area_resize, bilinear_resize, dilate, nearest_resize

if TYPE_CHECKING:
    import torch
    import torch.nn.functional as tf

    from fastforks._core.image import ImageLike
    from fastforks.detection._api import DetectionModel
    from fastforks.pose._api import PoseModel
else:
    torch = lazy("torch")
    tf = lazy("torch.nn.functional")
__all__ = ["Anonymized", "anonymize"]

_FEATHER = 0.15  # of the ellipse radius: the blend ramps from 1 to 0 over the outer 15 %
_DILATE = 0.03  # of a person's shorter box side: how far the person mask is widened
_DUPLICATE = 0.5  # IoU above which a tracked face is the same as a detected one (drawn once)
_DETECT_SIDE = 1024  # longer side of a second detection pass on large images (faces above the anchors, ~500 px)
_F = np.float32


@dataclass(frozen=True)
class Anonymized:
    """Anonymised images and what was covered (on the CPU; NumPy arrays instead of tensors with `set_outputs("numpy")`).

    Attributes:
        images: `[T, 3, H, W]` uint8 RGB, the input with faces (and people) blurred or pixelated.
        mask: `[T, H, W]` bool, the pixels that were changed (more than half way).
        faces: `[N_t, 4]` float32 `(x0, y0, x1, y1)` pixel boxes of the faces covered per image (before `margin`;
            with `video=True` including the tracked faces the detector missed).
    """

    images: torch.Tensor | np.ndarray
    mask: torch.Tensor | np.ndarray
    faces: tuple[torch.Tensor | np.ndarray, ...]

    __repr__ = short_repr


def anonymize(  # noqa: PLR0913 - the images, the models and the look
    images: ImageLike | Sequence[ImageLike] | np.ndarray | torch.Tensor | str | Path,
    *,
    faces: str | PoseModel = "retinaface-resnet50",
    people: str | DetectionModel | None = None,
    method: Literal["blur", "pixelate"] = "blur",
    blocks: int = 8,
    margin: float = 0.2,
    score_threshold: float = 0.5,
    video: bool = False,
    hold: int = 15,
    mode: Literal["auto", "portable", "kernels"] = "auto",
    device: str | torch.device | None = None,
) -> Anonymized:
    """Blur or pixelate the faces (and optionally the people) of one image, several, or a video.

    ```python
    out = pose.anonymize("street.jpg")  # RetinaFace ResNet-50 (MIT), blurred faces
    out.images[0]  # [3, H, W] uint8
    out = pose.anonymize("clip/frames", video=True, method="pixelate")  # tracked: held over missed frames
    out = pose.anonymize(photos, people="rf-detr-seg-s-coco")  # whole people too (Apache-2.0)
    ```

    Args:
        images: One image (path, PIL, numpy HWC, torch CHW), a list, a `[T, H, W, 3]` / `[T, 3, H, W]` batch or a
            folder of images (natural order; one size).
        faces: Face detector id (`retinaface-resnet50`, `retinaface-mobilenet0.25`, `yunet-n`, `yunet-s`) or a
            loaded face `PoseModel` (it keeps its own `score_threshold` option, a warning if it is higher; for
            `video=True` load it with 0.1, so tracked faces can follow weak detections).
        people: Detection model id with instance masks (`rf-detr-seg-s-coco`) or a loaded one: its "person" masks
            are covered too (box-only models: the person boxes). None: faces only.
        method: `"blur"` (smooth) or `"pixelate"` (square cells).
        blocks: Cells across the shorter side of each face or person (>= 2; fewer: stronger).
        margin: Share of the face box size added on every side (the hair and ears; >= 0).
        score_threshold: Face score from which a face is covered; with `video=True` every such face starts a track
            and weaker detections down to 0.1 extend existing face tracks.
        video: Track the faces through the images in order and cover missed faces for up to `hold` frames.
        hold: Frames a tracked face stays covered after its last detection (`video=True`), also a face seen in only
            one frame.
        mode: Backend of the models loaded from ids.
        device: Device of the models loaded from ids (default: the best available); the images are blurred there.

    Returns:
        The `Anonymized` images.

    Raises:
        InputError: `blocks < 2`, a negative `margin` or `hold`, `score_threshold` outside `(0, 1)`, an unknown
            `method`, a `people` model without a "person" class, or images of different sizes.
    """
    from fastforks import detection  # noqa: PLC0415 - the task modules import this one
    from fastforks import pose as task  # noqa: PLC0415
    from fastforks.depth._api import Clip  # noqa: PLC0415 - the frame loader of `DepthModel.video`

    if method not in ("blur", "pixelate"):
        msg = f"method must be 'blur' or 'pixelate', got {method!r}"
        raise InputError(msg)
    if blocks < 2 or margin < 0 or hold < 0:  # noqa: PLR2004
        msg = f"need blocks >= 2, margin >= 0 and hold >= 0, got {blocks}, {margin}, {hold}"
        raise InputError(msg)
    if not 0 < score_threshold < 1:
        msg = f"score_threshold must be in (0, 1), got {score_threshold}"
        raise InputError(msg)
    load_threshold = min(LOW_SCORE, score_threshold) if video else score_threshold
    face_model = (
        task.load(faces, mode=mode, device=device, score_threshold=load_threshold) if isinstance(faces, str) else faces
    )
    loaded = getattr(face_model, "options", {}).get("score_threshold")
    if loaded is not None and loaded > load_threshold + 1e-6:
        warnings.warn(
            f"the face model was loaded with score_threshold={loaded}: faces scoring below it are not covered;"
            f" load it with score_threshold={load_threshold}",
            stacklevel=2,
        )
    person_model = detection.load(people, mode=mode, device=device) if isinstance(people, str) else people
    keep = query(person_model, ["person"]) if person_model is not None else (None, None)
    host = input_device(face_model) is arrays.HOST  # an array runner: NumPy frames, no torch
    outputs = arrays.get_outputs()
    clip = Clip(_images(images), input_device(face_model))
    size = (clip.shape[-2], clip.shape[-1])
    # every covered face starts a track: ByteTrack starts one only from track_thresh + NEW_TRACK_MARGIN
    bt = ByteTracker(track_thresh=score_threshold - NEW_TRACK_MARGIN, track_buffer=max(30, hold)) if video else None
    if bt is not None:
        bt.outputs = "numpy"
    look = {"method": method, "blocks": blocks, "margin": margin}
    out: list[Any] = []
    masks: list[Any] = []
    covered: list[np.ndarray] = []
    for start in range(0, clip.shape[0], BATCH):
        ids = list(range(start, min(clip.shape[0], start + BATCH)))
        x = clip[ids]
        found = _detect(face_model, x)
        persons = person_model(model_input(person_model, x), text=keep[0]) if person_model is not None else None
        for k, (det_boxes, det_scores) in enumerate(found):
            boxes = _face_boxes(det_boxes, det_scores, score_threshold, bt, hold)
            person = persons[k] if persons is not None else None
            cover = _cover_frame if host else _cover_frame_torch
            image, mask = cover(x[k], person, keep[1], boxes, size, **look)  # ty: ignore[invalid-argument-type]
            out.append(image)
            masks.append(mask)
            covered.append(boxes)
    if host:
        result = Anonymized(np.stack(out), np.stack(masks), tuple(covered))
        return result if outputs == "numpy" else _as_tensors(result)
    return Anonymized(torch.stack(out), torch.stack(masks), tuple(torch.from_numpy(b) for b in covered))


def _as_tensors(r: Anonymized) -> Anonymized:
    """`r` (NumPy arrays) with torch tensors, as the CPU result of a torch run."""
    return Anonymized(
        arrays.to_torch(cast("np.ndarray", r.images)),
        arrays.to_torch(cast("np.ndarray", r.mask)),
        tuple(arrays.to_torch(cast("np.ndarray", b)) for b in r.faces),
    )


def _images(images: Any) -> Any:  # noqa: ANN401 - see anonymize
    """A single image as a one-image list, else the frames."""
    if isinstance(images, str | Path) and Path(images).is_file():
        return [str(images)]
    if (isinstance(images, np.ndarray) or arrays.is_tensor(images)) and images.ndim == 3:  # noqa: PLR2004 - HWC / CHW
        return [images]
    if not (isinstance(images, str | Path | np.ndarray | Sequence) or arrays.is_tensor(images)):
        return [images]  # PIL and other single images
    return as_frames(images)


def _f32(x: Any) -> np.ndarray:  # noqa: ANN401 - a tensor or an array
    """A float32 NumPy copy of a model output on any device."""
    return np.array(arrays.to_numpy(x), dtype=np.float32)


def _detect(model: Any, x: Any) -> list[tuple[np.ndarray, np.ndarray]]:  # noqa: ANN401
    """Float32 `(boxes, scores)` of the faces of each image of `x`.

    Images larger than `_DETECT_SIDE` are also searched at that size (the face detectors miss or cut faces larger
    than their anchors); a face found in both is kept once, as the union of its two boxes.
    """
    found = [(_f32(r.boxes), _f32(r.scores)) for r in model(model_input(model, x))]
    h, w = x.shape[-2:]
    scale = _DETECT_SIDE / max(h, w)
    if scale >= 1:
        return found
    shrunk = (max(1, round(h * scale)), max(1, round(w * scale)))
    small = area_resize(x, shrunk) if isinstance(x, np.ndarray) else tf.interpolate(x, size=shrunk, mode="area")
    back = np.array([w / shrunk[1], h / shrunk[0]] * 2, dtype=np.float32)
    out = []
    for (boxes, scores), r in zip(found, model(model_input(model, small)), strict=True):
        big, big_scores = _f32(r.boxes) * back, _f32(r.scores)
        if len(boxes) and len(big):
            iou = box_iou(big.astype(np.float64), boxes.astype(np.float64))
            best, j = iou.max(1), iou.argmax(1)
            dup = best >= _DUPLICATE
            j = j[dup]
            boxes[j, :2] = np.minimum(boxes[j, :2], big[dup, :2])
            boxes[j, 2:] = np.maximum(boxes[j, 2:], big[dup, 2:])
            scores[j] = np.maximum(scores[j], big_scores[dup])
            big, big_scores = big[~dup], big_scores[~dup]
        out.append((np.concatenate([boxes, big]), np.concatenate([scores, big_scores])))
    return out


def _face_boxes(
    boxes: np.ndarray, scores: np.ndarray, threshold: float, bt: ByteTracker | None, hold: int
) -> np.ndarray:
    """`[N, 4]` float32 boxes of one image's faces: the detections above `threshold`, plus tracked and held faces."""
    sure = boxes[scores >= threshold]
    if bt is None:
        return sure
    seen = bt.update(np.concatenate([boxes, scores[:, None]], 1))
    for t in bt.tracked:  # a face seen once is held when missed (ByteTrack drops a new track missed next frame)
        t.activated = True
    extra = np.concatenate([seen.boxes, bt.lost_tracks(hold).boxes])
    if len(extra) and len(sure):
        extra = extra[box_iou(extra.astype(np.float64), sure.astype(np.float64)).max(1) < _DUPLICATE]
    return np.concatenate([sure, extra])


def _widen(boxes: np.ndarray, margin: float, size: tuple[int, int]) -> np.ndarray:
    """Boxes grown by `margin` of their size on every side, those with no area in the image dropped (not clipped)."""
    wh = boxes[:, 2:] - boxes[:, :2]
    m = _F(margin)
    grown = np.concatenate([boxes[:, :2] - m * wh, boxes[:, 2:] + m * wh], 1)
    return grown[clip_boxes(grown, size)[1]]


def _cover_frame(  # noqa: PLR0913
    frame: np.ndarray,
    people: Any,  # noqa: ANN401 - a DetectionResult or None
    keep: np.ndarray | None,
    boxes: np.ndarray,
    size: tuple[int, int],
    *,
    method: str,
    blocks: int,
    margin: float,
) -> tuple[np.ndarray, np.ndarray]:
    """The uint8 `[3, H, W]` image and the bool `[H, W]` mask of one NumPy frame with its faces (and people) covered."""
    frame, alpha = frame.copy(), np.zeros(size, _F)
    if people is not None:
        _cover_people_np(frame, alpha, people, keep, method=method, blocks=blocks)
    for box in _widen(boxes, margin, size):
        _cover_np(frame, alpha, box, None, method=method, blocks=blocks)
    return np.clip(np.rint(frame * _F(255)), 0, 255).astype(np.uint8), alpha > 0.5  # noqa: PLR2004


def _cover_frame_torch(  # noqa: PLR0913
    frame: torch.Tensor,
    people: Any,  # noqa: ANN401 - a DetectionResult or None
    keep: np.ndarray | None,
    boxes: np.ndarray,
    size: tuple[int, int],
    *,
    method: str,
    blocks: int,
    margin: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`_cover_frame` for a torch frame (on its device; the results on the CPU)."""
    frame, alpha = frame.clone(), torch.zeros(size, device=frame.device)
    if people is not None:
        _cover_people(frame, alpha, people, keep, method=method, blocks=blocks)
    for box in _widen(boxes, margin, size):
        _cover(frame, alpha, torch.from_numpy(box), None, method=method, blocks=blocks)
    return (frame * 255).round().clamp(0, 255).to(torch.uint8).cpu(), (alpha > 0.5).cpu()  # noqa: PLR2004


def _cover(  # noqa: PLR0913
    frame: torch.Tensor,
    alpha: torch.Tensor,
    box: torch.Tensor,
    shape: torch.Tensor | None,
    *,
    method: str,
    blocks: int,
) -> None:
    """Blur / pixelate `frame` (`[3, H, W]` float, in place) in `box`, blended by a feathered ellipse or `shape`.

    The ellipse is inscribed in the whole `box`, which may reach outside the image (a face cut by the border), and
    then cut to the image; `shape` matches the box, which then lies inside the image.
    """
    bx0, by0 = math.floor(float(box[0])), math.floor(float(box[1]))
    bx1, by1 = math.ceil(float(box[2])), math.ceil(float(box[3]))
    x0, y0, x1, y1 = max(bx0, 0), max(by0, 0), min(bx1, frame.shape[-1]), min(by1, frame.shape[-2])
    patch = frame[:, y0:y1, x0:x1]
    h, w = patch.shape[-2:]
    if h < 1 or w < 1:
        return
    side = min(bx1 - bx0, by1 - by0)  # the cell size of the whole box, also where the image cuts it
    cells = (max(1, round(blocks * h / side)), max(1, round(blocks * w / side)))
    small = tf.interpolate(patch[None], size=cells, mode="area")
    if method == "blur":
        big = tf.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)[0]
    else:
        big = tf.interpolate(small, size=(h, w), mode="nearest")[0]
    if shape is None:  # a feathered ellipse inscribed in the box
        ys = (torch.arange(y0 - by0, y1 - by0, device=frame.device) + 0.5) / (by1 - by0) * 2 - 1
        xs = (torch.arange(x0 - bx0, x1 - bx0, device=frame.device) + 0.5) / (bx1 - bx0) * 2 - 1
        r = (ys[:, None] ** 2 + xs[None] ** 2).sqrt()
        a = ((1 - r) / _FEATHER).clamp(0, 1)
    else:
        a = shape.float()
    frame[:, y0:y1, x0:x1] = a * big + (1 - a) * patch
    alpha[y0:y1, x0:x1] = torch.maximum(alpha[y0:y1, x0:x1], a)


def _cover_people(  # noqa: PLR0913
    frame: torch.Tensor,
    alpha: torch.Tensor,
    det: Any,  # noqa: ANN401 - a DetectionResult
    keep: np.ndarray | None,
    *,
    method: str,
    blocks: int,
) -> None:
    """Cover every "person" of a detection result: its mask (or box) dilated, cut to its box."""
    if keep is not None:
        det = det[torch.isin(det.labels, torch.as_tensor(keep, device=det.labels.device))]
    size = (frame.shape[-2], frame.shape[-1])
    boxes = det.boxes.float().to(frame.device)
    for k in range(len(det)):
        w, h = float(boxes[k, 2] - boxes[k, 0]), float(boxes[k, 3] - boxes[k, 1])
        r = max(1, round(_DILATE * min(w, h)))
        box, ok = clip_boxes(boxes[k : k + 1] + torch.tensor([-r, -r, r, r], device=frame.device), size)
        if not ok[0]:
            continue
        x0, y0 = math.floor(float(box[0, 0])), math.floor(float(box[0, 1]))
        x1, y1 = math.ceil(float(box[0, 2])), math.ceil(float(box[0, 3]))
        if det.masks is None:
            shape = torch.ones(y1 - y0, x1 - x0, device=frame.device)
        else:
            m = det.masks[k, y0:y1, x0:x1].to(frame.device, torch.float32)[None, None]
            shape = tf.max_pool2d(m, 2 * r + 1, stride=1, padding=r)[0, 0]
        _cover(frame, alpha, box[0], shape, method=method, blocks=blocks)


def _cover_np(  # noqa: PLR0913
    frame: np.ndarray,
    alpha: np.ndarray,
    box: np.ndarray,
    shape: np.ndarray | None,
    *,
    method: str,
    blocks: int,
) -> None:
    """`_cover` for a NumPy frame: the same float32 operations in torch's CPU order, so the same bits (no torch)."""
    bx0, by0 = math.floor(float(box[0])), math.floor(float(box[1]))
    bx1, by1 = math.ceil(float(box[2])), math.ceil(float(box[3]))
    x0, y0, x1, y1 = max(bx0, 0), max(by0, 0), min(bx1, frame.shape[-1]), min(by1, frame.shape[-2])
    patch = frame[:, y0:y1, x0:x1]
    h, w = patch.shape[-2:]
    if h < 1 or w < 1:
        return
    side = min(bx1 - bx0, by1 - by0)  # the cell size of the whole box, also where the image cuts it
    cells = (max(1, round(blocks * h / side)), max(1, round(blocks * w / side)))
    small = area_resize(patch, cells)
    big = bilinear_resize(small, (h, w)) if method == "blur" else nearest_resize(small, (h, w))
    if shape is None:  # a feathered ellipse inscribed in the box
        ys = (np.arange(y0 - by0, y1 - by0, dtype=_F) + _F(0.5)) / _F(by1 - by0) * _F(2) - _F(1)
        xs = (np.arange(x0 - bx0, x1 - bx0, dtype=_F) + _F(0.5)) / _F(bx1 - bx0) * _F(2) - _F(1)
        r = np.sqrt(ys[:, None] * ys[:, None] + xs[None] * xs[None])
        a = np.clip((_F(1) - r) / _F(_FEATHER), 0, 1)
    else:
        a = shape.astype(_F)
    frame[:, y0:y1, x0:x1] = a * big + (_F(1) - a) * patch
    alpha[y0:y1, x0:x1] = np.maximum(alpha[y0:y1, x0:x1], a)


def _cover_people_np(  # noqa: PLR0913
    frame: np.ndarray,
    alpha: np.ndarray,
    det: Any,  # noqa: ANN401 - a DetectionResult (torch or NumPy)
    keep: np.ndarray | None,
    *,
    method: str,
    blocks: int,
) -> None:
    """`_cover_people` for a NumPy frame."""
    labels = arrays.to_numpy(det.labels)
    chosen = np.arange(len(labels)) if keep is None else np.flatnonzero(np.isin(labels, keep))
    size = (frame.shape[-2], frame.shape[-1])
    boxes = arrays.to_numpy(det.boxes).astype(_F)
    for k in chosen.tolist():
        w, h = float(boxes[k, 2] - boxes[k, 0]), float(boxes[k, 3] - boxes[k, 1])
        r = max(1, round(_DILATE * min(w, h)))
        box, ok = clip_boxes(boxes[k : k + 1] + np.array([-r, -r, r, r], _F), size)
        if not ok[0]:
            continue
        x0, y0 = math.floor(float(box[0, 0])), math.floor(float(box[0, 1]))
        x1, y1 = math.ceil(float(box[0, 2])), math.ceil(float(box[0, 3]))
        if det.masks is None:
            shape = np.ones((y1 - y0, x1 - x0), _F)
        else:
            shape = dilate(arrays.to_numpy(det.masks[k, y0:y1, x0:x1]).astype(_F), r)
        _cover_np(frame, alpha, box[0], shape, method=method, blocks=blocks)
