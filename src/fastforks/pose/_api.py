"""Pose estimation API: `list_models`, `model_card`, `load`, and the model / result types."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, TypeAlias, cast

import numpy as np

from fastforks._core import arrays
from fastforks._core import model as core
from fastforks._core.api import task_api
from fastforks._core.bench import BenchInputs, BenchSize, input_device, synthetic_image
from fastforks._core.errors import InputError
from fastforks._core.image import ImageLike, is_batch, to_rgb_batch
from fastforks._core.instances import Instances
from fastforks._core.labels import label_set
from fastforks._core.lazy import lazy
from fastforks._core.linux_graph_defaults import PoseBoxes
from fastforks._core.model import Backend
from fastforks._core.tasks import spec
from fastforks.pose._runner import PEOPLE, MeshRunner

if TYPE_CHECKING:
    from collections.abc import Mapping

    import torch

    from fastforks.pose._runner import Runner
    from fastforks.stereo.geometry.mesh import Mesh
else:
    torch = lazy("torch")


__all__ = ["Backend", "PoseMeshResult", "PoseModel", "PoseResult", "list_models", "load", "model_card"]

TASK = "pose"


def _pairs(limbs: str) -> tuple[tuple[int, int], ...]:
    """`"a-b c-d"` -> `((a, b), (c, d))`."""
    return tuple((int(a), int(b)) for a, b in (limb.split("-") for limb in limbs.split()))


SKELETONS: dict[str, tuple[tuple[int, int], ...]] = {  # limbs as keypoint index pairs, per keypoint label set
    "coco-keypoints-17": _pairs(
        "15-13 13-11 16-14 14-12 11-12 5-11 6-12 5-6 5-7 6-8 7-9 8-10 1-2 0-1 0-2 1-3 2-4 3-5 4-6"
    ),
    # mmpose `configs/_base_/datasets/coco_wholebody.py` `skeleton_info`: the body, ankle -> toes / heel, and each
    # hand root -> its five fingers joint by joint (the 68 face points have no limbs)
    "coco-wholebody-133": _pairs(
        "15-13 13-11 16-14 14-12 11-12 5-11 6-12 5-6 5-7 6-8 7-9 8-10 1-2 0-1 0-2 1-3 2-4 3-5 4-6"
        " 15-17 15-18 15-19 16-20 16-21 16-22"
        " 91-92 92-93 93-94 94-95 91-96 96-97 97-98 98-99 91-100 100-101 101-102 102-103"
        " 91-104 104-105 105-106 106-107 91-108 108-109 109-110 110-111"
        " 112-113 113-114 114-115 115-116 112-117 117-118 118-119 119-120 112-121 121-122 122-123 123-124"
        " 112-125 125-126 126-127 127-128 112-129 129-130 130-131 131-132"
    ),
    # mmpose `halpe26.py`, `coco_wholebody_hand.py`, `ap10k.py` `skeleton_info`; `lapa.py` has none (face landmarks)
    "halpe-26": _pairs(
        "15-13 13-11 11-19 16-14 14-12 12-19 17-18 18-19 18-5 5-7 7-9 18-6 6-8 8-10 1-2 0-1 0-2 1-3 2-4 3-5 4-6"
        " 15-20 15-22 15-24 16-21 16-23 16-25"
    ),
    "coco-wholebody-hand-21": _pairs(
        "0-1 1-2 2-3 3-4 0-5 5-6 6-7 7-8 0-9 9-10 10-11 11-12 0-13 13-14 14-15 15-16 0-17 17-18 18-19 19-20"
    ),
    "lapa-106": (),
    "face-5": (),  # RetinaFace landmarks: points only
    "face-478": (),  # MediaPipe face mesh: points only
    "ap10k-17": _pairs("0-1 0-2 1-2 2-3 3-4 3-5 5-6 6-7 3-8 8-9 9-10 4-11 11-12 12-13 4-14 14-15 15-16"),
    # sapiens2 keypoints308 `skeleton_info`: the body, ankle -> toes / heel, each wrist -> its five fingers (no face)
    "goliath-308": _pairs(
        "13-11 11-9 14-12 12-10 9-10 5-9 6-10 5-6 5-7 6-8 7-62 8-41 1-2 0-1 0-2 1-3 2-4 3-5 4-6"
        " 13-15 13-16 13-17 14-18 14-19 14-20"
        " 62-45 45-44 44-43 43-42 62-49 49-48 48-47 47-46 62-53 53-52 52-51 51-50 62-57 57-56 56-55 55-54"
        " 62-61 61-60 60-59 59-58"
        " 41-24 24-23 23-22 22-21 41-28 28-27 27-26 26-25 41-32 32-31 31-30 30-29 41-36 36-35 35-34 34-33"
        " 41-40 40-39 39-38 38-37"
    ),
}
# MHR70 (SAM 3D Body) corresponds keypoint by keypoint to the first 63 of goliath-308; the limbs stay within those
SKELETONS["mhr-70"] = SKELETONS["goliath-308"]
# SOMA (GEM-X): the 77 public joints below the virtual root, each joint -> its parent (the hips are the root)
SKELETONS["soma-77"] = _pairs(
    "1-0 2-1 3-2 4-3 5-4 6-5 7-6 8-6 9-6 10-6 11-3 12-11 13-12 14-13 15-14 16-15 17-16 18-17 19-14 20-19 21-20 22-21"
    " 23-22 24-14 25-24 26-25 27-26 28-27 29-14 30-29 31-30 32-31 33-32 34-14 35-34 36-35 37-36 38-37 39-3 40-39 41-40"
    " 42-41 43-42 44-43 45-44 46-45 47-42 48-47 49-48 50-49 51-50 52-42 53-52 54-53 55-54 56-55 57-42 58-57 59-58 60-59"
    " 61-60 62-42 63-62 64-63 65-64 66-65 67-0 68-67 69-68 70-69 71-70 72-0 73-72 74-73 75-74 76-75"
)

BoxesLike: TypeAlias = "torch.Tensor | np.ndarray | Sequence[Sequence[float]] | Instances"
"""Person boxes `[P, 4]` `(x0, y0, x1, y1)` in input pixels: a tensor, array, nested list, or a detection result."""


@dataclass(frozen=True, kw_only=True)
class PoseResult(Instances):
    """Keypoints of the people in one image, on the model's device: `Instances` (boxes, scores) with keypoints.

    Indexing selects people like `Instances` (`result[result.scores > 0.5]`, keypoints included); `save(path)` writes
    `to_list()` as `.json`.

    Attributes:
        keypoints: `[P, K, 2]` float32 keypoint positions `(x, y)` in pixels of the input image (pixel centres at
            integer coordinates).
        keypoint_scores: `[P, K]` float32 keypoint confidence (heatmap models: the heatmap peak, about 0..1).
        boxes: `[P, 4]` float32 person boxes `(x0, y0, x1, y1)` in input pixels (top-down: the boxes given).
        scores: `[P]` float32 person confidence (top-down: the mean keypoint score).
        labels: `None` (every instance is a person).
        masks: `None`.
        class_names: Empty.
        keypoint_names: Name of every keypoint (the card's label set), index = keypoint `K`.
        skeleton: Limbs as pairs of keypoint indices (for drawing).
        model: Versioned model id.
        backend: The backend that produced the result.
        options: Load options that differ from the validated defaults.
    """

    labels: torch.Tensor | None = None
    masks: torch.Tensor | None = None
    class_names: tuple[str, ...] = ()
    keypoints: torch.Tensor
    keypoint_scores: torch.Tensor
    keypoint_names: tuple[str, ...]
    skeleton: tuple[tuple[int, int], ...]

    _per_instance: ClassVar[tuple[str, ...]] = (*Instances._per_instance, "keypoints", "keypoint_scores")  # noqa: SLF001

    def to_list(self) -> list[dict[str, Any]]:
        """One dict per person: `box`, `score` and `keypoints` (`{name: (x, y, score)}`)."""
        kps, kss = self.keypoints.tolist(), self.keypoint_scores.tolist()
        return [
            {
                "box": box,
                "score": score,
                "keypoints": {n: (*xy, s) for n, xy, s in zip(self.keypoint_names, kp, ks, strict=True)},
            }
            for box, score, kp, ks in zip(self.boxes.tolist(), self.scores.tolist(), kps, kss, strict=True)
        ]


@dataclass(frozen=True, kw_only=True)
class PoseMeshResult(PoseResult):
    """`PoseResult` of a body mesh recovery model: also a 3D mesh and the body model's parameters per person.

    The 3D positions are in metres with the camera's axes (x right, y down, z forward) around the body's own origin;
    add `translation` to place them in the camera frame. The camera is a pinhole with focal length `focal` and the
    principal point in the image centre.

    Attributes:
        keypoints_3d: `[P, K, 3]` 3D keypoints (`keypoint_names`).
        vertices: `[P, V, 3]` mesh vertices.
        translation: `[P, 3]` body origin in the camera frame.
        focal: `[P]` focal length in pixels of the input image.
        scale_params: `[P, S]` skeleton scale components of the body model.
        shape_params: `[P, N]` identity shape components of the body model.
        joint_coords: `[P, J, 3]` skeleton joint positions.
        joint_rotations: `[P, J, 3, 3]` joint rotations (model card: global or relative to the parent).
        global_rot: `[P, 3]` root rotation (euler angles, radians); `None` if the model has none (MHR models only).
        body_pose: `[P, 133]` body pose parameters (MHR models only, else `None`).
        hand_pose: `[P, 108]` hand pose parameters, left then right (MHR models only, else `None`).
        expression_params: `[P, 72]` face expression components (MHR models only, else `None`).
        model_params: `[P, 204]` the parameters the body model was posed with (MHR models only, else `None`).
        hand_boxes: `[P, 2, 4]` boxes `(x0, y0, x1, y1)` of the left and right hand in input pixels (MHR models only).
        hands_used: `[P, 2]` bool: whether the hand decoder's result of the left / right hand was used (MHR only).
        faces: `[F, 3]` int64 vertex indices of the mesh, the same for every person.
    """

    keypoints_3d: torch.Tensor
    vertices: torch.Tensor
    translation: torch.Tensor
    focal: torch.Tensor
    scale_params: torch.Tensor
    shape_params: torch.Tensor
    joint_coords: torch.Tensor
    joint_rotations: torch.Tensor
    faces: torch.Tensor
    global_rot: torch.Tensor | None = None
    body_pose: torch.Tensor | None = None
    hand_pose: torch.Tensor | None = None
    expression_params: torch.Tensor | None = None
    model_params: torch.Tensor | None = None
    hand_boxes: torch.Tensor | None = None
    hands_used: torch.Tensor | None = None

    _per_instance: ClassVar[tuple[str, ...]] = (
        *PoseResult._per_instance,  # noqa: SLF001
        "keypoints_3d",
        "vertices",
        "translation",
        "focal",
        "global_rot",
        "body_pose",
        "hand_pose",
        "scale_params",
        "shape_params",
        "expression_params",
        "model_params",
        "joint_coords",
        "joint_rotations",
        "hand_boxes",
        "hands_used",
    )

    def mesh(self, person: int = 0) -> Mesh:
        """The mesh of one person in the camera frame (`vertices + translation`), to `save` as `.ply`, `.glb`, ...

        Args:
            person: Index of the person.

        Raises:
            IndexError: No such person.
        """
        from fastforks.stereo.geometry.mesh import Mesh  # noqa: PLC0415 - mesh results only

        one = self[person]
        if arrays.is_tensor(one.vertices):  # NumPy outputs stay NumPy (no torch)
            one = one.to("cpu")
        return Mesh(one.vertices[0] + one.translation[0], one.faces)

    def to_list(self) -> list[dict[str, Any]]:
        """`PoseResult.to_list` with `keypoints_3d` (`{name: (x, y, z)}`), `translation` and `focal` per person."""
        rows = super().to_list()
        extra = zip(self.keypoints_3d.tolist(), self.translation.tolist(), self.focal.tolist(), strict=True)
        for row, (points, translation, focal) in zip(rows, extra, strict=True):
            row["keypoints_3d"] = {n: tuple(xyz) for n, xyz in zip(self.keypoint_names, points, strict=True)}
            row["translation"] = translation
            row["focal"] = focal
        return rows


class PoseModel(core.Model):
    """A loaded pose estimator. Call it with an image (or a batch) and, for top-down models, the person boxes.

    Body mesh recovery models return `PoseMeshResult`s.

    `module()` (portable) is the network on person crops: RGB `[B, 3, h, w]` in `[0, 1]` at the network size (e.g.
    256x192) -> heatmaps `[B, K, h / 4, w / 4]`; the cropping and the keypoint decoding are not part of it.

    Besides the attributes of `fastforks.Model`:

    Attributes:
        keypoint_names: Name of every keypoint (index = keypoint).
        skeleton: Limbs as pairs of keypoint indices.
        needs_boxes: Whether calls need person boxes (top-down models).
    """

    _list_images = 1
    _per_input = ("boxes",)

    _runner: Runner
    _mesh: Mapping[str, tuple[int, ...]]  # per-person shapes of the mesh outputs (`MeshRunner`), else empty

    def __init__(self, runner: Runner, backend: Backend, options: Mapping[str, Any]) -> None:
        """Wrap a runner (built by `load`)."""
        super().__init__(runner, backend, options)
        names = self.variant.output_info["label_set"]
        self.keypoint_names = label_set(names)
        self.skeleton = SKELETONS[names]  # a new label set comes with its limbs
        self.needs_boxes = runner.needs_boxes
        self._mesh = runner.mesh_shapes if isinstance(runner, MeshRunner) else {}

    def __call__(
        self, image: ImageLike, *, boxes: BoxesLike | Sequence[BoxesLike] | None = None
    ) -> PoseResult | list[PoseResult]:
        """Estimate the keypoints of the people in an image.

        Args:
            image: Image (path, PIL, numpy HWC / BHWC, or torch CHW / BCHW; see `fastforks._core.image`).
            boxes: Top-down models: one box per person, `[P, 4]` `(x0, y0, x1, y1)` in input pixels (a tensor, array,
                list, or a `fastforks.detection` result); a batch takes a list with one per image. `[]` (no people)
                gives an empty result.

        Returns:
            One `PoseResult` (the people in box order); a batch (BHWC / BCHW) gives a list with one per image.

        Raises:
            InputError: Unsupported image, missing, malformed or flipped boxes, or boxes for a model that finds the
                people itself.
        """
        x = to_rgb_batch(image, self._device)
        batch = is_batch(image)
        per_image = self._boxes(boxes, x.shape[0], batch=batch)
        if self._runner.batch == 1 or x.shape[0] == 1:
            box_input = PoseBoxes(image, boxes) if not batch and arrays.is_tensor(boxes) else None
            outs = [
                self._raw(x[i : i + 1], b, graph_input=image if b is None else box_input)
                for i, b in enumerate(per_image)
            ]
        elif not self.needs_boxes:
            outs = self._raw_images(x)
        else:
            outs = self._raw_batch(x, per_image)
        results = [self._result(out, b) for out, b in zip(outs, per_image, strict=True)]
        return results if batch else results[0]

    def _boxes(self, boxes: Any, n: int, *, batch: bool) -> list[torch.Tensor | None]:  # noqa: ANN401
        if not self.needs_boxes:
            if boxes is not None:
                msg = f"{self.variant.ref} finds the people itself; it takes no boxes"
                raise InputError(msg)
            return [None] * n
        if boxes is None:
            msg = (
                f"{self.variant.ref} is a top-down model: pass boxes=[P, 4] person boxes (x0, y0, x1, y1), e.g. "
                "from fastforks.detection (the person class) or ground truth"
            )
            raise InputError(msg)
        if not batch:
            return [_boxes_tensor(boxes, self._device)]
        if isinstance(boxes, Instances | np.ndarray) or arrays.is_tensor(boxes) or not isinstance(boxes, Sequence):
            msg = f"a batch of {n} images takes a list of {n} box arrays (one per image), got {type(boxes).__name__}"
            raise InputError(msg)
        if len(boxes) != n:
            msg = f"a batch of {n} images takes {n} box arrays, got {len(boxes)}"
            raise InputError(msg)
        return [_boxes_tensor(b, self._device) for b in boxes]

    def _empty(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        k = len(self.keypoint_names)
        shapes: dict[str, tuple[int, ...]] = {"keypoints": (k, 2), "keypoint_scores": (k,), "scores": (), **self._mesh}
        bools = spec(TASK).bool_outputs
        if self._arrays:
            return {  # ty: ignore[invalid-return-type] - an array runner: NumPy where the base is torch-typed
                name: np.zeros((0, *shape), bool if name in bools else np.float32) for name, shape in shapes.items()
            }
        return {
            name: x.new_zeros((0, *shape), dtype=torch.bool if name in bools else torch.float32)
            for name, shape in shapes.items()
        }

    def _raw(
        self, x: torch.Tensor, boxes: torch.Tensor | None, *, graph_input: object = None
    ) -> dict[str, torch.Tensor]:
        if boxes is not None and boxes.shape[0] == 0:
            return self._empty(x)
        _check_fractions(x, boxes)
        with self._session(graph_input=graph_input):
            return self._runner(x, boxes)

    def _raw_images(self, x: torch.Tensor) -> list[dict[str, torch.Tensor]]:
        """A one-stage runner on a batch: `batch` images per `estimate_batch` call (`None`: as `batch_pixels` allow)."""
        pixels = self._runner.batch_pixels
        step = self._runner.batch or (max(1, pixels // (x.shape[-2] * x.shape[-1])) if pixels else x.shape[0])
        outs: list[dict[str, torch.Tensor]] = []
        for s in range(0, x.shape[0], step):
            chunk = x[s : s + step]
            with self._session():
                outs += self._runner.estimate_batch(chunk, cast("list[torch.Tensor]", [None] * chunk.shape[0]))
        return outs

    def _raw_batch(self, x: torch.Tensor, boxes: list[torch.Tensor | None]) -> list[dict[str, torch.Tensor]]:
        """A `TopDown` runner on a batch: the images with people in groups of up to `PEOPLE` boxes, one call each."""
        outs = [self._empty(x) for _ in boxes]
        groups: list[list[int]] = []
        total = PEOPLE
        for i, b in enumerate(boxes):
            assert b is not None  # noqa: S101 - top-down: `_boxes` gave one tensor per image
            if not b.shape[0]:
                continue
            _check_fractions(x, b)
            if total + b.shape[0] > PEOPLE:
                groups.append([])
                total = 0
            groups[-1].append(i)
            total += b.shape[0]
        for g in groups:
            with self._session():
                got = self._runner.estimate_batch(x[g], [cast("torch.Tensor", boxes[i]) for i in g])
            for i, out in zip(g, got, strict=True):
                outs[i] = out
        return outs

    def _result(self, out: dict[str, torch.Tensor], boxes: torch.Tensor | None) -> PoseResult:
        k = len(self.keypoint_names)
        p = out["keypoints"].shape[0]
        shapes = {"keypoints": (p, k, 2), "keypoint_scores": (p, k), "boxes": (p, 4), "scores": (p,)}
        shapes |= {name: (p, *shape) for name, shape in self._mesh.items()}
        out = self._check_outputs(out, shapes)
        fields: dict[str, Any] = {
            "keypoints": out["keypoints"],
            "keypoint_scores": out["keypoint_scores"],
            "boxes": out["boxes"] if boxes is None else _copy(boxes),  # not the caller's (a view of their input)
            "scores": out["scores"],
            "keypoint_names": self.keypoint_names,
            "skeleton": self.skeleton,
            "model": self.variant.ref,
            "backend": self.backend,
            "options": self.options,
        }
        if not self._mesh:
            return PoseResult(**fields)
        faces = _copy(cast("MeshRunner", self._runner).faces)  # the result owns its arrays
        return PoseMeshResult(**fields, **{name: out[name] for name in self._mesh}, faces=faces)


def _copy(boxes: Any) -> Any:  # noqa: ANN401 - tensor or array
    return boxes.copy() if isinstance(boxes, np.ndarray) else boxes.clone()


_BOX_LIMIT = 1e18  # far beyond any image; crop centres, padded sizes and areas stay finite in float32


def _check_fractions(x: torch.Tensor, boxes: torch.Tensor | None) -> None:
    if boxes is not None and min(x.shape[-2:]) >= 32 and float(boxes.max()) <= 1:  # noqa: PLR2004 - fractions
        warnings.warn(
            "all boxes are <= 1: they are pixels of the image, not fractions (multiply by the width / height)",
            stacklevel=5,
        )


def _boxes_tensor(value: Any, device: torch.device) -> torch.Tensor:  # noqa: ANN401
    """Person boxes -> `[P, 4]` float32 on `device` (a NumPy array on `arrays.HOST`: no torch).

    Raises:
        InputError: Not a finite real `[P, 4]` array, or a flipped box (`x1 < x0` or `y1 < y0`).
    """
    if isinstance(value, Instances):
        value = value.boxes
    host = device is arrays.HOST
    try:
        if arrays.is_tensor(value):
            value = arrays.to_numpy(value)
        t = np.asarray(value)
        if t.dtype == object or t.dtype.kind not in "biuf":
            msg = f"not a numeric array (dtype {t.dtype})"
            raise ValueError(msg)  # noqa: TRY301
    except (TypeError, ValueError, RuntimeError) as e:
        msg = f"boxes: not a numeric array ({e})"
        raise InputError(msg) from e
    if t.size == 0:
        return cast("torch.Tensor", np.zeros((0, 4), np.float32)) if host else torch.zeros(0, 4, device=device)
    if t.dtype.kind == "b" or t.ndim != 2 or t.shape[1] != 4:  # noqa: PLR2004 - (x0, y0, x1, y1)
        msg = f"boxes must be a real [P, 4] array (x0, y0, x1, y1), got {t.dtype} {list(t.shape)}"
        raise InputError(msg)
    t = t.astype(np.float32)
    if not (np.abs(t) < _BOX_LIMIT).all():  # NaN compares false
        msg = f"boxes has non-finite values or values beyond +-{_BOX_LIMIT:g} (padding the crop would overflow)"
        raise InputError(msg)
    if bad := np.flatnonzero((t[:, 2] < t[:, 0]) | (t[:, 3] < t[:, 1])).tolist():
        msg = f"boxes are (x0, y0, x1, y1) with x1 >= x0 and y1 >= y0; box {bad[0]} is {t[bad[0]].tolist()}"
        raise InputError(msg)
    return cast("torch.Tensor", t) if host else torch.from_numpy(t).to(device)


def bench_inputs(model: PoseModel, size: BenchSize) -> BenchInputs:
    """`fastforks bench` call: one synthetic image `[3, H, W]` and (top-down) one person box per 128 px of width."""
    h, w = size.height, size.width
    if not model.needs_boxes:
        return (synthetic_image(h, w, input_device(model))[0],), {}
    n = max(1, w // 128)
    x0 = torch.arange(n, dtype=torch.float32) * (w / n)
    boxes = torch.stack((x0, torch.full_like(x0, h * 0.1), x0 + w / n * 0.9, torch.full_like(x0, h * 0.95)), -1)
    device = input_device(model)
    return (synthetic_image(h, w, device)[0],), {"boxes": boxes if device is arrays.HOST else boxes.to(device)}


list_models, model_card, load = task_api(TASK, PoseModel)
