"""Nodes of the tracked video pipelines: objects segmented per track, poses per track, faces anonymised."""

from __future__ import annotations

import functools
from typing import Any, cast

import torch

import fastforks
from fastforks._core import registry
from fastforks.depth._api import Clip
from fastforks.detection._tracks import LOW_SCORE
from fastforks.detection._video import as_frames, names_list, query, track_clip, track_rows
from fastforks.pose import anonymize, track_poses
from fastforks.promptable_segmentation import segment_instances

from . import convert
from .nodes import (
    _DTYPE_TIP,
    _WIDTH_TIP,
    DTYPES,
    POSE_STYLE,
    _Frames,
    _mm,
    _Node,
    _out_device,
    check_model,
    load,
    model_input,
    node_errors,
)
from .nodes_sfm import BACKENDS, _backend_error, _helper

NO_PEOPLE = "none"  # Anonymize: faces only
_BODY = frozenset({"coco-keypoints-17", "coco-wholebody-133"})  # the keypoint sets the OpenPose output maps
_FRAMES_TIP = "The frames of one video in time order (one size)."
_THRESHOLD_TIP = (
    "Detection score from which a new track starts (from +0.1) and an existing one goes on; weaker detections"
    " down to 0.1 only extend tracks (ByteTrack)."
)
_DETECTOR_TIP = (
    "Finds the objects in every frame. The default knows the 80 COCO classes (person, car, dog, ...); for any other"
    " text pick an open-vocabulary model (Grounding DINO, OWLv2)."
)


def _backend_tip(node: str) -> str:
    return (
        "auto: what measured fastest on this machine (our CUDA kernels where faster, else PyTorch). portable: plain"
        f" PyTorch on any device. kernels: our kernels only; a model without them fails with a message. {node} has no"
        " MLX path (the tracker runs in PyTorch)."
    )


def _chw(frames: torch.Tensor) -> torch.Tensor:
    """ComfyUI's `[T, H, W, C]` batch as RGB torch frames `[T, 3, H, W]` (a view, no copy)."""
    return frames[..., :3].permute(0, 3, 1, 2)


def _images(frames: list[torch.Tensor] | torch.Tensor) -> torch.Tensor:
    """`[3, H, W]` float frames (or a `[T, 3, H, W]` batch) as a ComfyUI IMAGE on the output device."""
    return convert.to_image(list(frames), _out_device())


class TrackDetector(_Node):
    """The `detector` dropdown of the tracking nodes: every detection model (open vocabulary or COCO classes)."""

    TASK = "detection"
    DEFAULT = "dfine-l-coco"  # Apache-2.0; needs no transformers, unlike the open-vocabulary models


class TrackSegmenter(_Node):
    """The `segmenter` dropdown of Track and segment: the promptable models that take box prompts."""

    TASK = "promptable_segmentation"
    DEFAULT = "sam2.1-hiera-tiny"  # the library's default (Apache-2.0)
    PROMPTS = frozenset({"boxes"})

    @classmethod
    def lists(cls, mid: str) -> bool:
        """The models a box prompt runs."""
        return cls.runs(mid)


@functools.cache
def _top_down(mid: str) -> bool:
    """Whether a pose model estimates given person boxes (its runner's `needs_boxes`; imports the model code)."""
    card = fastforks.model_card(mid)
    return bool(getattr(registry.import_model(card).RUNNERS["portable"], "needs_boxes", True))


class TrackPoseModel(_Node):
    """The `model` dropdown of Track poses: top-down body models (COCO 17 or whole-body 133 keypoints)."""

    TASK = "pose"
    DEFAULT = "rtmpose-m"  # the library's default of track_poses (Apache-2.0)

    @classmethod
    def lists(cls, mid: str) -> bool:
        """Top-down models of the COCO body keypoints (the OpenPose output needs them)."""
        return fastforks.model_card(mid).output_info.get("label_set") in _BODY and _top_down(mid)


class TrackPeople(TrackDetector):
    """The `detector` dropdown of Track poses: the default is RTMDet-m person (Apache-2.0)."""

    DEFAULT = "rtmdet-m-person"


class FaceModel(_Node):
    """The `faces` dropdown of Anonymize: the face detectors."""

    TASK = "pose"
    DEFAULT = "retinaface-resnet50"  # MIT

    @classmethod
    def lists(cls, mid: str) -> bool:
        """The face detectors (five landmarks)."""
        return fastforks.model_card(mid).output_info.get("label_set") == "face-5"


class _Tracking(_Node):
    """A node with several model dropdowns (`DROPDOWNS`), backends without MLX."""

    NAME = ""  # how the backend messages name the node
    DROPDOWNS: dict[str, type[_Node]] = {}  # noqa: RUF012 - read-only, set per node

    @classmethod
    def dropdowns(cls) -> dict[str, type[_Node]]:
        """The model dropdowns, in this node's pack."""
        return {name: _helper(base, commercial_only=cls.COMMERCIAL_ONLY) for name, base in cls.DROPDOWNS.items()}

    @classmethod
    def _models(cls, tips: dict[str, str]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, helper in cls.dropdowns().items():
            entries, opts = model_input(helper)
            out[name] = (entries, {**opts, "tooltip": f"{tips[name]} {opts.get('tooltip', '')}".strip()})
        out["backend"] = (BACKENDS, {"default": "auto", "tooltip": _backend_tip(cls.NAME)})
        out["dtype"] = (DTYPES, {"default": "auto", "tooltip": _DTYPE_TIP})
        return out

    @classmethod
    def _check(cls, backend: str | None, models: dict[str, str | None], *, unused: str = "") -> bool | str:
        """Each dropdown as the one-model nodes check theirs, the backend without `mlx`. `unused`: not loaded."""
        if backend is not None and (msg := _backend_error(backend, cls.NAME)):
            return msg
        for name, helper in cls.dropdowns().items():
            value = models.get(name)
            if value == NO_PEOPLE:
                continue
            if (msg := check_model(value, helper, used=name != unused)) is not True:
                return msg
        return True

    @classmethod
    def _load(cls, label: str, backend: str, dtype: str, options: dict[str, Any] | None = None) -> Any:  # noqa: ANN401
        if msg := _backend_error(backend, cls.NAME):
            raise ValueError(msg)
        return load(label, backend, dtype, options)


def _frames_check(frames: torch.Tensor, name: str = "frames") -> None:
    if frames.shape[0] < 1:
        msg = f"{name}: no images"
        raise ValueError(msg)


class TrackSegment(_Tracking):
    """Every object of the named classes segmented in every frame of a video, with a stable id per object."""

    DESCRIPTION = (
        "Finds the named classes in every frame (an open-vocabulary detector for any text, a COCO one for its"
        " classes), links the boxes into tracks (ByteTrack, one id per object) and segments each track with SAM 2."
        " A track the detector misses keeps its mask for up to hold frames (its predicted box). Outputs: the frames"
        " with one colour per id, the mask of all tracks (or of track_id) and the tracks as JSON."
    )
    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("preview", "mask", "tracks")
    OUTPUT_TOOLTIPS = (
        "The frames with each track's mask in its own colour (half transparent).",
        "1 on the tracks (track_id 0) or on the one track (track_id > 0).",
        "JSON: one list per frame of {id, box, score, class_name, held}.",
    )
    NAME = "Track and segment"
    DROPDOWNS = {"detector": TrackDetector, "segmenter": TrackSegmenter}  # noqa: RUF012

    @classmethod
    def VALIDATE_INPUTS(  # noqa: N802 - ComfyUI's name  # ty: ignore[invalid-method-override]
        cls, detector: str | None = None, segmenter: str | None = None, backend: str | None = None
    ) -> bool | str:
        """The model dropdowns and the backend (no MLX)."""
        return cls._check(backend, {"detector": detector, "segmenter": segmenter})

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        models = cls._models(
            {
                "detector": _DETECTOR_TIP,
                "segmenter": "Segments each tracked box (SAM 2, SAM, ...).",
            }
        )
        return {
            "required": {
                "frames": ("IMAGE", {"tooltip": _FRAMES_TIP}),
                "classes": (
                    "STRING",
                    {"default": "person", "tooltip": "Comma-separated class names, e.g. 'person, dog'."},
                ),
                **models,
                "score_threshold": (
                    "FLOAT",
                    {"default": 0.3, "min": 0.01, "max": 0.99, "step": 0.01, "tooltip": _THRESHOLD_TIP},
                ),
                "hold": (
                    "INT",
                    {
                        "default": 5,
                        "min": 0,
                        "max": 300,
                        "tooltip": "Frames a missed object keeps its mask (at its predicted box); 0: detected only.",
                    },
                ),
                "track_id": (
                    "INT",
                    {"default": 0, "min": 0, "max": 100000, "tooltip": "The id the mask output shows; 0: all."},
                ),
            }
        }

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        frames: torch.Tensor,
        classes: str,
        detector: str,
        segmenter: str,
        backend: str,
        dtype: str,
        score_threshold: float,
        hold: int,
        track_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor, str]:
        """Track and segment the clip."""
        _frames_check(frames)
        det = self._load(detector, backend, dtype)
        sam = self._load(segmenter, backend, dtype)
        _mm().throw_exception_if_processing_interrupted()
        with node_errors():
            r = segment_instances(
                _Frames(frames, passes=2),
                classes,
                detector=det,
                segmenter=sam,
                score_threshold=score_threshold,
                hold=hold,
            )
        labels = cast("torch.Tensor", r.labels)  # torch outputs: ComfyUI never switches to NumPy
        colours = convert.palette(256)
        out = []
        for t in range(labels.shape[0]):
            ids = labels[t].long()
            image = _chw(frames[t : t + 1])[0].float().cpu()
            tint = colours[(ids - 1) % 255 + 1].permute(2, 0, 1)
            seen = (ids > 0)[None]
            out.append(torch.where(seen, 0.5 * image + 0.5 * tint, image))
        mask = (labels == track_id) if track_id else (labels > 0)
        return _images(out), mask.float().to(_out_device()), convert.to_json(r.to_list())


class TrackObjects(_Tracking):
    """The boxes of every object of the named classes in every frame of a video, with a stable id per object."""

    DESCRIPTION = (
        "Finds the named classes in every frame (an open-vocabulary detector for any text, a COCO one for its"
        " classes) and links the boxes into tracks (ByteTrack, one id per object). A track the detector misses keeps"
        " its predicted box for up to hold frames. Outputs: the frames with each track's box and id, and the tracks"
        " as JSON (no segmentation: see Track and segment for masks)."
    )
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("preview", "tracks")
    OUTPUT_TOOLTIPS = (
        "The frames with each track's box and id in its own colour.",
        "JSON: one list per frame of {id, box [x1, y1, x2, y2 pixels], score, class_name, held}.",
    )
    NAME = "Track objects"
    DROPDOWNS = {"detector": TrackDetector}  # noqa: RUF012

    @classmethod
    def VALIDATE_INPUTS(  # noqa: N802 - ComfyUI's name  # ty: ignore[invalid-method-override]
        cls, detector: str | None = None, backend: str | None = None
    ) -> bool | str:
        """The detector dropdown and the backend (no MLX)."""
        return cls._check(backend, {"detector": detector})

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        models = cls._models({"detector": _DETECTOR_TIP})
        return {
            "required": {
                "frames": ("IMAGE", {"tooltip": _FRAMES_TIP}),
                "classes": (
                    "STRING",
                    {"default": "person", "tooltip": "Comma-separated class names, e.g. 'person, dog'."},
                ),
                **models,
                "score_threshold": (
                    "FLOAT",
                    {"default": 0.3, "min": 0.01, "max": 0.99, "step": 0.01, "tooltip": _THRESHOLD_TIP},
                ),
                "hold": (
                    "INT",
                    {"default": 5, "min": 0, "max": 300, "tooltip": "Frames a missed object keeps its box; 0: none."},
                ),
                "line_width": ("INT", {"default": 2, "min": 1, "max": 16, "tooltip": "Box line width in pixels."}),
            }
        }

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        frames: torch.Tensor,
        classes: str,
        detector: str,
        backend: str,
        dtype: str,
        score_threshold: float,
        hold: int,
        line_width: int,
    ) -> tuple[torch.Tensor, str]:
        """Track the objects of the clip."""
        _frames_check(frames)
        names = names_list(classes)
        if names is None:
            msg = 'classes: name the classes to track, e.g. "person, dog"'
            raise ValueError(msg)
        det = self._load(detector, backend, dtype)
        _mm().throw_exception_if_processing_interrupted()
        with node_errors():
            text, keep = query(det, names)
            clip = Clip(as_frames(_Frames(frames)), det.device)
            per_frame = track_clip(clip, det, text=text, keep=keep, score_threshold=score_threshold, hold=hold)
        class_names = tuple(names) if text is not None else tuple(getattr(det, "class_names", ()))
        rows, shown = [], []
        for t, ft in enumerate(per_frame):
            both = ft.both()
            frame = [{**r, "held": k >= len(ft.tracks)} for k, r in enumerate(track_rows(both, class_names))]
            rows.append(frame)
            shown.append(
                convert.draw_boxes(_chw(frames[t : t + 1])[0].float(), both.boxes, both.ids.tolist(), width=line_width)
            )
        return _images(shown), convert.to_json(rows)


class TrackPoses(_Tracking):
    """The keypoints of every person in every frame of a video, with a stable id per person, smoothed over time."""

    DESCRIPTION = (
        "Finds the people in every frame, links them into tracks (ByteTrack, one id per person), estimates the"
        " keypoints of each track (top-down) and smooths them over time per track (One-Euro filter). Outputs: the"
        " poses on black (style openpose: the pose ControlNet input), the keypoints with ids as JSON and OpenPose JSON"
        " per frame (BODY_18, person_id = the track id)."
    )
    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("preview", "keypoints", "openpose")
    OUTPUT_TOOLTIPS = (
        "The poses on black, drawn in `style`.",
        "JSON: one list per frame of {id, box, keypoints: {name: [x, y, score]}} (smoothed).",
        "JSON: one OpenPose dict per frame (people with pose_keypoints_2d and person_id).",
    )
    NAME = "Track poses"
    DROPDOWNS = {"model": TrackPoseModel, "detector": TrackPeople}  # noqa: RUF012 - model first, as on every node

    @classmethod
    def VALIDATE_INPUTS(  # noqa: N802 - ComfyUI's name  # ty: ignore[invalid-method-override]
        cls, detector: str | None = None, model: str | None = None, backend: str | None = None
    ) -> bool | str:
        """The model dropdowns and the backend (no MLX)."""
        return cls._check(backend, {"detector": detector, "model": model})

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        models = cls._models(
            {
                "detector": "Finds the people in every frame (a person class or open vocabulary).",
                "model": "Estimates the keypoints in each person box (top-down; DWPose / RTMW: whole body).",
            }
        )
        return {
            "required": {
                "frames": ("IMAGE", {"tooltip": _FRAMES_TIP}),
                **models,
                "score_threshold": (
                    "FLOAT",
                    {"default": 0.5, "min": 0.01, "max": 0.99, "step": 0.01, "tooltip": _THRESHOLD_TIP},
                ),
                "min_cutoff": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 100.0,
                        "step": 0.1,
                        "tooltip": "One-Euro cutoff at rest, in Hz: lower is smoother and lags more; 0: no smoothing.",
                    },
                ),
                "beta": (
                    "FLOAT",
                    {
                        "default": 5.0,
                        "min": 0.0,
                        "max": 1000.0,
                        "step": 0.5,
                        "tooltip": "How fast the cutoff rises with speed (per person height per second): higher"
                        " follows fast motion with less lag.",
                    },
                ),
                "fps": ("FLOAT", {"default": 30.0, "min": 1.0, "max": 1000.0, "tooltip": "Frame rate of the video."}),
                "keypoint_threshold": (
                    "FLOAT",
                    {
                        "default": 0.3,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "Keypoint score from which a keypoint is drawn and written to OpenPose (else 0).",
                    },
                ),
                "line_width": ("INT", {"default": 4, "min": 1, "max": 64, "tooltip": _WIDTH_TIP}),
            },
            "optional": POSE_STYLE,
        }

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        frames: torch.Tensor,
        detector: str,
        model: str,
        backend: str,
        dtype: str,
        score_threshold: float,
        min_cutoff: float,
        beta: float,
        fps: float,
        keypoint_threshold: float,
        line_width: int,
        style: str = "openpose",
    ) -> tuple[torch.Tensor, str, str]:
        """Track the people of the clip and estimate their poses."""
        _frames_check(frames)
        det = self._load(detector, backend, dtype)
        est = self._load(model, backend, dtype)
        _mm().throw_exception_if_processing_interrupted()
        with node_errors():
            r = track_poses(
                _Frames(frames, passes=2),  # the detector, then the pose model on the frames with people
                detector=det,
                model=est,
                score_threshold=score_threshold,
                min_cutoff=min_cutoff or None,
                beta=beta,
                fps=fps,
            )
            openpose = [r.openpose(t, threshold=keypoint_threshold) for t in range(len(r.ids))]
        drawn = [
            convert.draw_pose(
                kp,
                sc,
                r.skeleton,
                r.size,
                threshold=keypoint_threshold,
                width=line_width,
                style=style,
                names=r.keypoint_names,
            )
            for kp, sc in zip(r.keypoints, r.keypoint_scores, strict=True)
        ]
        return _images(drawn), convert.to_json(r.to_list()), convert.to_json(openpose)


class Anonymize(_Tracking):
    """Faces (and optionally whole people) blurred or pixelated, in photos or a video."""

    DESCRIPTION = (
        "Blurs or pixelates the faces RetinaFace / YuNet detects and, with a people detector, the people. With video"
        " on, the faces are tracked so a face the detector misses in a few frames stays covered. Licence plates are not"
        " covered. No guarantee: a missed face stays visible (RetinaFace ResNet-50 on WIDER FACE: 96 % of the easy,"
        " 77 % of the hard faces, 48 % of those 10-16 px high); check the mask. Outputs: the images, the mask of the"
        " covered pixels and the face boxes as JSON."
    )
    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("images", "mask", "faces")
    OUTPUT_TOOLTIPS = (
        "The anonymised images.",
        "1 where a pixel was covered (more than half).",
        "JSON: one list per image of face boxes [x0, y0, x1, y1] in pixels (before margin).",
    )
    NAME = "Anonymize"
    DROPDOWNS = {"faces": FaceModel, "people": TrackDetector}  # noqa: RUF012

    @classmethod
    def VALIDATE_INPUTS(  # noqa: N802 - ComfyUI's name  # ty: ignore[invalid-method-override]
        cls, faces: str | None = None, people: str | None = None, backend: str | None = None
    ) -> bool | str:
        """The model dropdowns and the backend (no MLX)."""
        return cls._check(backend, {"faces": faces, "people": people})

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:  # noqa: N802 - ComfyUI's name
        """ComfyUI inputs."""
        models = cls._models(
            {
                "faces": "Finds the faces (RetinaFace: MIT; YuNet: BSD-3, smaller).",
                "people": "Also covers every person: masks of a segmenting detector (RF-DETR Seg), else boxes.",
            }
        )
        entries, opts = models["people"]
        models["people"] = ([NO_PEOPLE, *entries], {**opts, "default": NO_PEOPLE})
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "Photos, or the frames of a video in time order (one size)."}),
                **models,
                "method": (
                    ["blur", "pixelate"],
                    {"default": "blur", "tooltip": "blur: smooth; pixelate: square cells."},
                ),
                "blocks": (
                    "INT",
                    {
                        "default": 8,
                        "min": 2,
                        "max": 64,
                        "tooltip": "Cells across each face or person; fewer: stronger.",
                    },
                ),
                "margin": (
                    "FLOAT",
                    {
                        "default": 0.2,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.05,
                        "tooltip": "Share of the face box size added on every side (hair, ears).",
                    },
                ),
                "score_threshold": (
                    "FLOAT",
                    {"default": 0.5, "min": 0.01, "max": 0.99, "step": 0.01, "tooltip": "Face score to cover."},
                ),
                "video": (
                    "BOOLEAN",
                    {"default": False, "tooltip": "The images are one video: track the faces over missed frames."},
                ),
                "hold": (
                    "INT",
                    {
                        "default": 15,
                        "min": 0,
                        "max": 300,
                        "tooltip": "Frames a tracked face stays covered after its last detection (video on).",
                    },
                ),
            }
        }

    def run(  # noqa: PLR0913 - the node's inputs
        self,
        *,
        images: torch.Tensor,
        faces: str,
        people: str,
        backend: str,
        dtype: str,
        method: str,
        blocks: int,
        margin: float,
        score_threshold: float,
        video: bool,
        hold: int,
    ) -> tuple[torch.Tensor, torch.Tensor, str]:
        """Cover the faces (and people) of every image."""
        _frames_check(images, "images")
        load_threshold = min(LOW_SCORE, score_threshold) if video else score_threshold  # as `anonymize` loads it
        face_model = self._load(faces, backend, dtype, {"score_threshold": load_threshold})
        person_model = None if people == NO_PEOPLE else self._load(people, backend, dtype)
        _mm().throw_exception_if_processing_interrupted()
        with node_errors():
            r = anonymize(
                _Frames(images),
                faces=face_model,
                people=person_model,
                method=method,  # ty: ignore[invalid-argument-type]
                blocks=blocks,
                margin=margin,
                score_threshold=score_threshold,
                video=video,
                hold=hold,
            )
        images, mask = cast("torch.Tensor", r.images), cast("torch.Tensor", r.mask)  # torch outputs, as above
        out = images.to(_out_device()).permute(0, 2, 3, 1).float().div_(255)
        return out, mask.float().to(_out_device()), convert.to_json(list(r.faces))


NODES = (
    ("TrackObjects", TrackObjects, "Track objects ({pack})"),
    ("TrackSegment", TrackSegment, "Track and segment objects ({pack})"),
    ("TrackPoses", TrackPoses, "Track poses ({pack})"),
    ("Anonymize", Anonymize, "Anonymize faces ({pack})"),
)
