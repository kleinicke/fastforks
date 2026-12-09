"""Pose video: the people of a video tracked with ids, their keypoints per frame, smoothed over time.

With array runners (MLX) and NumPy outputs the whole pipeline is NumPy: no PyTorch is imported.

Steps: a person detector in every frame -> ByteTrack links the boxes into tracks with ids -> a top-down pose model
on each track's box (the people of 8 frames in one call) -> a One-Euro filter per track (`tracking.filters`) on
the keypoints, its speed term scaled by the track's box height (the same smoothing near and far from the camera).
`PoseVideo.openpose(t)` gives a frame as OpenPose JSON (BODY_18, the ControlNet pose layout), `save_openpose`
writes every frame.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from fastforks._core import arrays
from fastforks._core.errors import InputError
from fastforks._core.labels import label_set
from fastforks._core.lazy import lazy
from fastforks._core.outputs import short_repr
from fastforks.detection._video import BATCH, as_frames, clip_boxes, input_device, model_input, query, track_clip
from fastforks.tracking.filters import HostOneEuroFilter, OneEuroFilter

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

    from fastforks._core.image import ImageLike
    from fastforks.detection._api import DetectionModel
    from fastforks.pose._api import PoseModel
else:
    torch = lazy("torch")
__all__ = ["PoseVideo", "openpose_people", "track_poses"]

# OpenPose BODY_18 (COCO-18) from COCO-17: nose, neck (between the shoulders), right arm, left arm, right leg,
# left leg, right / left eye, right / left ear
_BODY_18 = (0, -1, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3)
_WHOLEBODY = 133  # COCO-WholeBody: body 0-16, feet 17-22, face 23-90, left hand 91-111, right hand 112-132


@dataclass(frozen=True)
class PoseVideo:
    """The tracked people of a video and their keypoints per frame (on the CPU).

    The tensors are NumPy arrays with `fastforks.set_outputs("numpy")` (and with MLX models always torch-free).

    Attributes:
        ids: `[P_t]` int64 track ids per frame (a person keeps its id while tracked).
        boxes: `[P_t, 4]` float32 `(x0, y0, x1, y1)` pixel boxes per frame (the tracks' boxes the pose model used).
        keypoints: `[P_t, K, 2]` float32 `(x, y)` pixels per frame, smoothed over time (unless `min_cutoff=None`).
        keypoint_scores: `[P_t, K]` float32 keypoint confidences per frame (not smoothed).
        keypoint_names: Name of every keypoint (the pose model's label set).
        skeleton: Limbs as pairs of keypoint indices (for drawing).
        size: `(H, W)` of the frames.
    """

    ids: tuple[torch.Tensor | np.ndarray, ...]
    boxes: tuple[torch.Tensor | np.ndarray, ...]
    keypoints: tuple[torch.Tensor | np.ndarray, ...]
    keypoint_scores: tuple[torch.Tensor | np.ndarray, ...]
    keypoint_names: tuple[str, ...]
    skeleton: tuple[tuple[int, int], ...]
    size: tuple[int, int]

    __repr__ = short_repr

    def to_list(self) -> list[list[dict[str, Any]]]:
        """One list per frame of `{id, box, keypoints: {name: (x, y, score)}}` (pixels), e.g. for JSON."""
        out = []
        for ids, boxes, kps, kss in zip(self.ids, self.boxes, self.keypoints, self.keypoint_scores, strict=True):
            out.append(
                [
                    {
                        "id": int(i),
                        "box": box,
                        "keypoints": {n: (*xy, s) for n, xy, s in zip(self.keypoint_names, kp, ks, strict=True)},
                    }
                    for i, box, kp, ks in zip(ids.tolist(), boxes.tolist(), kps.tolist(), kss.tolist(), strict=True)
                ]
            )
        return out

    def openpose(self, t: int, *, threshold: float = 0.0) -> dict[str, Any]:
        """Frame `t` as OpenPose JSON: BODY_18 `pose_keypoints_2d` (and face / hands for 133-keypoint models).

        Args:
            t: Frame index.
            threshold: Keypoints with a lower score are written as `0, 0, 0` (OpenPose's "not found").

        Returns:
            `{"version": 1.3, "people": [{"person_id": [id], "pose_keypoints_2d": [x, y, c, ...], ...}],
            "canvas_width": W, "canvas_height": H}`, pixels.

        Raises:
            InputError: A pose model whose keypoints do not start with the 17 COCO body points.
        """
        h, w = self.size
        people = openpose_people(self.keypoints[t], self.keypoint_scores[t], self.keypoint_names, threshold=threshold)
        for person, i in zip(people, self.ids[t].tolist(), strict=True):
            person["person_id"] = [int(i)]
        return {"version": 1.3, "people": people, "canvas_width": w, "canvas_height": h}

    def save_openpose(self, folder: str | Path, *, threshold: float = 0.0) -> list[Path]:
        """Write every frame as `<folder>/<t:012d>_keypoints.json` (OpenPose's naming); returns the paths."""
        root = Path(folder)
        root.mkdir(parents=True, exist_ok=True)
        paths = []
        for t in range(len(self.ids)):
            p = root / f"{t:012d}_keypoints.json"
            p.write_text(json.dumps(self.openpose(t, threshold=threshold)))
            paths.append(p)
        return paths


def openpose_people(
    keypoints: torch.Tensor | np.ndarray,
    scores: torch.Tensor | np.ndarray,
    names: Sequence[str],
    *,
    threshold: float = 0.0,
) -> list[dict[str, Any]]:
    """OpenPose `people` entries of one image (`[P, K, 2]` pixels, `[P, K]` scores of a COCO-body pose model).

    Raises:
        InputError: Keypoints that do not start with the 17 COCO body points (`names[:17]`).
    """
    if tuple(names[:17]) != label_set("coco-keypoints-17"):
        msg = (
            "OpenPose JSON needs a pose model whose keypoints start with the 17 COCO body points (RTMPose, DWPose,"
            f" ViTPose, ...); this one has {list(names[:5])}..."
        )
        raise InputError(msg)
    host = isinstance(keypoints, np.ndarray)  # NumPy in, NumPy math (no torch)
    xy: Any = np.asarray(keypoints, np.float32) if host else cast("torch.Tensor", keypoints).float().cpu()
    c: Any = np.asarray(scores, np.float32) if host else cast("torch.Tensor", scores).float().cpu()
    neck_xy, neck_c = (xy[:, 5] + xy[:, 6]) / 2, (np.minimum if host else torch.minimum)(c[:, 5], c[:, 6])
    order: Any = np.array([max(k, 0) for k in _BODY_18]) if host else torch.tensor([max(k, 0) for k in _BODY_18])
    body_xy, body_c = xy[:, order], c[:, order]
    body_xy[:, 1], body_c[:, 1] = neck_xy, neck_c
    people = []
    for p in range(xy.shape[0]):
        person = {"person_id": [-1], "pose_keypoints_2d": _flat(body_xy[p], body_c[p], threshold)}
        if len(names) == _WHOLEBODY:
            person["face_keypoints_2d"] = _flat(xy[p, 23:91], c[p, 23:91], threshold)
            person["hand_left_keypoints_2d"] = _flat(xy[p, 91:112], c[p, 91:112], threshold)
            person["hand_right_keypoints_2d"] = _flat(xy[p, 112:133], c[p, 112:133], threshold)
        people.append(person)
    return people


def _flat(xy: Any, c: Any, threshold: float) -> list[float]:  # noqa: ANN401 - torch or NumPy
    rows = (np.concatenate if isinstance(xy, np.ndarray) else torch.cat)([xy, c[:, None]], 1)
    rows[c < threshold] = 0
    return [round(v, 3) for v in rows.flatten().tolist()]


def track_poses(  # noqa: PLR0913 - the video, the two models, the smoothing and the tracker
    frames: Sequence[ImageLike] | np.ndarray | torch.Tensor | str | Path,
    *,
    detector: str | DetectionModel = "rtmdet-m-person",
    model: str | PoseModel = "rtmpose-m",
    score_threshold: float = 0.5,
    min_cutoff: float | None = 1.0,
    beta: float = 5.0,
    fps: float = 30.0,
    mode: Literal["auto", "portable", "kernels"] = "auto",
    device: str | torch.device | None = None,
    **tracker: float,
) -> PoseVideo:
    """Track the people of a video and estimate their keypoints in every frame, smoothed per track.

    ```python
    out = pose.track_poses("clip/frames")  # rtmdet-m-person + rtmpose-m, both Apache-2.0
    out.ids[10], out.keypoints[10]  # frame 10: [P] track ids, [P, 17, 2] pixels
    out.save_openpose("clip/openpose")  # one OpenPose JSON per frame, with person_id = the track id
    ```

    Args:
        frames: The frames in time order (paths, PIL, numpy HWC, torch CHW; one size), a `[T, H, W, 3]` /
            `[T, 3, H, W]` batch or a folder of images (natural order).
        detector: Detection model id or a loaded `DetectionModel`; its "person" class is used (an open-vocabulary
            detector is asked for "person").
        model: Top-down pose model id or a loaded `PoseModel` (RTMPose, DWPose, ViTPose, HRNet ...).
        score_threshold: Person detection score that starts (from `+ 0.1`) and extends a track (ByteTrack
            `track_thresh`); lower detections down to 0.1 only extend existing tracks.
        min_cutoff: One-Euro cutoff in Hz at rest (lower: smoother, more lag); None: no smoothing.
        beta: One-Euro speed coefficient, per box height per second (higher: less lag on fast motion).
        fps: Frame rate of the video (the filter's time step and the tracker's `frame_rate`).
        mode: Backend of the models loaded from ids.
        device: Device of the models loaded from ids (default: the best available).
        **tracker: Other `ByteTracker` settings (`match_thresh`, `track_buffer`).

    Returns:
        The `PoseVideo`.

    Raises:
        InputError: A detector without a "person" class, a bottom-up pose model, `score_threshold` outside
            `(0, 1)`, a non-positive `fps` or `min_cutoff`, a negative `beta`, or frames of different sizes.
    """
    from fastforks import detection  # noqa: PLC0415 - the task modules import this one
    from fastforks import pose as task  # noqa: PLC0415
    from fastforks.depth._api import Clip  # noqa: PLC0415 - the frame loader of `DepthModel.video`

    if not 0 < score_threshold < 1:
        msg = f"score_threshold must be in (0, 1), got {score_threshold}"
        raise InputError(msg)
    if not fps > 0 or (min_cutoff is not None and not min_cutoff > 0) or not beta >= 0:
        msg = f"need fps > 0, min_cutoff > 0 (or None) and beta >= 0, got {fps}, {min_cutoff}, {beta}"
        raise InputError(msg)
    det = detection.load(detector, mode=mode, device=device) if isinstance(detector, str) else detector
    est = task.load(model, mode=mode, device=device) if isinstance(model, str) else model
    if not getattr(est, "needs_boxes", True):
        msg = f"{getattr(est, 'model', model)} finds the people itself; track_poses needs a top-down model (rtmpose-m)"
        raise InputError(msg)
    text, keep = query(det, ["person"])
    clip = Clip(as_frames(frames), input_device(det))
    host = clip.device is arrays.HOST  # an array runner: the tracks and the smoothing are NumPy
    outputs = arrays.get_outputs()
    tracker.setdefault("frame_rate", fps)
    per_frame = track_clip(
        clip,
        det,
        text=text,
        keep=keep,
        score_threshold=score_threshold,
        hold=0,
        progress=None,
        outputs="numpy" if host else "torch",
        **tracker,
    )
    size = (clip.shape[-2], clip.shape[-1])
    ids, boxes = [], []
    for ft in per_frame:
        b, ok = clip_boxes(ft.tracks.boxes, size)
        ids.append(ft.tracks.ids[ok])
        boxes.append(b[ok])
    kps, kss = [], []
    for start in range(0, len(per_frame), BATCH):
        sel = list(range(start, min(len(per_frame), start + BATCH)))
        for r in est(model_input(est, clip[sel]), boxes=[boxes[t] for t in sel]):
            kps.append(_keypoints(r.keypoints, host=host))
            kss.append(_keypoints(r.keypoint_scores, host=host))
    if min_cutoff is not None:
        kps = _smooth(ids, boxes, kps, fps=fps, min_cutoff=min_cutoff, beta=beta)
    result = PoseVideo(
        tuple(ids), tuple(boxes), tuple(kps), tuple(kss), tuple(est.keypoint_names), tuple(est.skeleton), tuple(size)
    )
    return _as_tensors(result) if host and outputs != "numpy" else result


def _keypoints(x: Any, *, host: bool) -> Any:  # noqa: ANN401 - a model output on any device
    """A float32 CPU copy of a model output: a NumPy array (`host`) or a torch tensor."""
    if host:
        return np.array(arrays.to_numpy(x), dtype=np.float32)
    return arrays.to_torch(x).float().cpu() if isinstance(x, np.ndarray) else x.float().cpu()


def _as_tensors(r: PoseVideo) -> PoseVideo:
    """`r` (NumPy arrays) with torch tensors, as the CPU result of a torch run."""

    def t(parts: tuple[Any, ...]) -> tuple[Any, ...]:
        return tuple(arrays.to_torch(cast("np.ndarray", p)) for p in parts)

    return PoseVideo(t(r.ids), t(r.boxes), t(r.keypoints), t(r.keypoint_scores), r.keypoint_names, r.skeleton, r.size)


def _smooth(  # noqa: PLR0913
    ids: list[Any],
    boxes: list[Any],
    kps: list[Any],
    *,
    fps: float,
    min_cutoff: float,
    beta: float,
) -> list[Any]:
    """One One-Euro filter per track id, its `beta` divided by the box height each frame (scale-free speed).

    Torch tensors or NumPy arrays (the same float32 arithmetic, so the same results).
    """
    filters: dict[int, OneEuroFilter] = {}
    out = []
    for t, (frame_ids, frame_boxes, frame_kps) in enumerate(zip(ids, boxes, kps, strict=True)):
        host = isinstance(frame_kps, np.ndarray)
        smoothed = frame_kps.copy() if host else frame_kps.clone()
        for p, i in enumerate(frame_ids.tolist()):
            f = filters.setdefault(i, (HostOneEuroFilter if host else OneEuroFilter)(rate=fps, min_cutoff=min_cutoff))
            f.beta = beta / max(float(frame_boxes[p, 3] - frame_boxes[p, 1]), 1.0)
            smoothed[p] = f(frame_kps[p], timestamp=t / fps)
        out.append(smoothed)
    return out
