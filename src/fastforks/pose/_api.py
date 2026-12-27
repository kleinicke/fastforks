"""Pose estimation API: `list_models`, `model_card`, `load`, and the model / result types."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, TypeAlias, cast

import numpy as np

from fastforks._core import arrays, cameras
from fastforks._core import model as core
from fastforks._core.api import task_api
from fastforks._core.bench import BenchInputs, BenchSize, input_device, synthetic_image
from fastforks._core.errors import InputError
from fastforks._core.image import ImageLike, is_batch, to_rgb_batch
from fastforks._core.instances import Instances
from fastforks._core.labels import label_set
from fastforks._core.lazy import lazy
from fastforks._core.model import Backend
from fastforks._core.tasks import spec
from fastforks._core.upload import to_device
from fastforks.pose._gnm import LINKS
from fastforks.pose._runner import MeshRunner, TopDown

if TYPE_CHECKING:
    from collections.abc import Mapping

    import torch

    from fastforks.pose._render import MeshLook
    from fastforks.pose._runner import Runner
    from fastforks.stereo.geometry.mesh import Mesh
else:
    torch = lazy("torch")


__all__ = [
    "Backend",
    "GNMPoseResult",
    "MHRPoseResult",
    "Pose3DResult",
    "PoseMeshResult",
    "PoseModel",
    "PoseResult",
    "SOMAPoseResult",
    "UncertainPose3DResult",
    "list_models",
    "load",
    "model_card",
]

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
    "gnm-729": LINKS,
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
SKELETONS["smpl-24"] = _pairs(  # the SMPL kinematic tree
    "0-1 0-2 0-3 1-4 2-5 3-6 4-7 5-8 6-9 7-10 8-11 9-12 9-13 9-14 12-15 13-16 14-17 16-18 17-19 18-20 19-21 20-22 21-23"
)
SKELETONS["soma-77"] = _pairs(  # SOMA-X's public joints without the virtual root, each to its parent
    "0-1 1-2 2-3 3-4 4-5 5-6 6-7 6-8 6-9 6-10 3-11 11-12 12-13 13-14 14-15 15-16 16-17 17-18 14-19 19-20 "
    "20-21 21-22 22-23 14-24 24-25 25-26 26-27 27-28 14-29 29-30 30-31 31-32 32-33 14-34 34-35 35-36 "
    "36-37 37-38 3-39 39-40 40-41 41-42 42-43 43-44 44-45 45-46 42-47 47-48 48-49 49-50 50-51 42-52 52-53 "
    "53-54 54-55 55-56 42-57 57-58 58-59 59-60 60-61 42-62 62-63 63-64 64-65 65-66 0-67 67-68 68-69 69-70 "
    "70-71 0-72 72-73 73-74 74-75 75-76"
)

BoxesLike: TypeAlias = "torch.Tensor | np.ndarray | Sequence[Sequence[float]] | Instances"
"""Person boxes `[P, 4]` `(x0, y0, x1, y1)` in input pixels: a tensor, array, nested list, or a detection result."""
ArrayLike: TypeAlias = "torch.Tensor | np.ndarray | Sequence[Sequence[float]] | Sequence[Sequence[Sequence[float]]]"
"""Camera intrinsics `[3, 3]` or `[B, 3, 3]` in pixels: a tensor, array or nested list."""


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
class HandPoseResult(PoseResult):
    """`PoseResult` of a hand model that also gives the hand's 3D shape and which hand it is (MediaPipe).

    Attributes:
        keypoints_3d: `[P, K, 3]` 3D keypoints in metres around the hand's own centre, with the camera's axes (x right,
            y down, z forward). Where the hand is in front of the camera is not known.
        right_hand: `[P]` probability that it is the person's right hand (in a mirrored selfie: the left one).
    """

    keypoints_3d: torch.Tensor
    right_hand: torch.Tensor

    _per_instance: ClassVar[tuple[str, ...]] = (*PoseResult._per_instance, "keypoints_3d", "right_hand")  # noqa: SLF001

    def to_list(self) -> list[dict[str, Any]]:
        """`PoseResult.to_list` with `keypoints_3d` (`{name: (x, y, z)}`) and `right_hand` per hand."""
        rows = super().to_list()
        for row, points, right in zip(rows, self.keypoints_3d.tolist(), self.right_hand.tolist(), strict=True):
            row["keypoints_3d"] = {n: tuple(xyz) for n, xyz in zip(self.keypoint_names, points, strict=True)}
            row["right_hand"] = right
        return rows


@dataclass(frozen=True, kw_only=True)
class FaceMeshResult(PoseResult):
    """`PoseResult` of a face mesh model that also gives the landmarks' depth and the expression (MediaPipe).

    Attributes:
        keypoint_depths: `[P, K]` relative depth of each landmark in pixels of the input image (the scale of x), around
            the face's own centre: smaller is closer to the camera.
        blendshapes: `[P, 52]` expression scores in 0..1 (`blendshape_names`), or `None` without the load option
            `blendshapes=True`.
    """

    keypoint_depths: torch.Tensor
    blendshapes: torch.Tensor | None = None

    _per_instance: ClassVar[tuple[str, ...]] = (*PoseResult._per_instance, "keypoint_depths", "blendshapes")  # noqa: SLF001

    @property
    def blendshape_names(self) -> tuple[str, ...]:
        """Name of every column of `blendshapes` (`jawOpen`, `eyeBlinkLeft`, ...; left and right are the person's)."""
        return label_set("face-blendshapes-52")

    def to_list(self) -> list[dict[str, Any]]:
        """`PoseResult.to_list` with `keypoint_depths` (`{name: z}`) and any `blendshapes` (`{name: score}`)."""
        rows = super().to_list()
        for row, depths in zip(rows, self.keypoint_depths.tolist(), strict=True):
            row["keypoint_depths"] = dict(zip(self.keypoint_names, depths, strict=True))
        if self.blendshapes is not None:
            for row, scores in zip(rows, self.blendshapes.tolist(), strict=True):
                row["blendshapes"] = dict(zip(self.blendshape_names, scores, strict=True))
        return rows


@dataclass(frozen=True, kw_only=True)
class Pose3DResult(PoseResult):
    """`PoseResult` with a 3D position per keypoint.

    The 3D positions are in metres with the camera's axes (x right, y down, z forward) around the body's own origin;
    add `translation` to place them in the camera frame. The camera is the call's `intrinsics=` (the models that take
    them), else a pinhole with focal length `focal` and the principal point in the image centre.

    Attributes:
        keypoints_3d: `[P, K, 3]` 3D keypoints (`keypoint_names`).
        translation: `[P, 3]` body origin in the camera frame.
        focal: `[P]` focal length (fx) in pixels of the input image.
    """

    keypoints_3d: torch.Tensor
    translation: torch.Tensor
    focal: torch.Tensor

    _per_instance: ClassVar[tuple[str, ...]] = (
        *PoseResult._per_instance,  # noqa: SLF001
        "keypoints_3d",
        "translation",
        "focal",
    )

    def to_list(self) -> list[dict[str, Any]]:
        """`PoseResult.to_list` with `keypoints_3d` (`{name: (x, y, z)}`), `translation` and `focal` per person."""
        rows = super().to_list()
        extra = zip(self.keypoints_3d.tolist(), self.translation.tolist(), self.focal.tolist(), strict=True)
        for row, (points, translation, focal) in zip(rows, extra, strict=True):
            row["keypoints_3d"] = {n: tuple(xyz) for n, xyz in zip(self.keypoint_names, points, strict=True)}
            row["translation"] = translation
            row["focal"] = focal
        return rows


@dataclass(frozen=True, kw_only=True)
class UncertainPose3DResult(Pose3DResult):
    """`Pose3DResult` of a model that predicts how far off each keypoint may be (NLF).

    The body's own origin is the pelvis (keypoint 0). `keypoint_scores` is `exp(-keypoint_uncertainties)` and
    `scores` its mean.

    Attributes:
        keypoint_uncertainties: `[P, K]` the network's expected error of each keypoint, about metres; lower is better.
    """

    keypoint_uncertainties: torch.Tensor

    _per_instance: ClassVar[tuple[str, ...]] = (
        *Pose3DResult._per_instance,  # noqa: SLF001
        "keypoint_uncertainties",
    )


@dataclass(frozen=True, kw_only=True)
class PoseMeshResult(Pose3DResult):
    """`Pose3DResult` of a body mesh recovery model: also a 3D mesh per person.

    The body model's parameters are on its subclass (`MHRPoseResult`, `SOMAPoseResult`, `GNMPoseResult`).

    Attributes:
        vertices: `[P, V, 3]` mesh vertices, placed like `keypoints_3d`.
        faces: `[F, 3]` int64 vertex indices of the mesh, the same for every person.
        look: Colours and lines `render` draws the mesh with (GNM), or `None`: plain blue.
    """

    vertices: torch.Tensor
    faces: torch.Tensor
    look: MeshLook | None = None

    _per_instance: ClassVar[tuple[str, ...]] = (*Pose3DResult._per_instance, "vertices")  # noqa: SLF001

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

    def render(self, image: ImageLike, intrinsics: ArrayLike | None = None) -> torch.Tensor:
        """The meshes drawn over the photo, e.g. for `fastforks.save("overlay.png", result.render(image))`.

        Args:
            image: The image the result was estimated from.
            intrinsics: The `[3, 3]` camera of that call, if it was given one.

        Returns:
            `[3, H, W]` float32 RGB in 0..1 on the result's device.
        """
        from fastforks.pose import _render  # noqa: PLC0415 - mesh results only

        one = self if arrays.is_tensor(self.vertices) else self.to("cpu")
        photo = to_rgb_batch(image, one.vertices.device)[0]
        if not len(one):
            return photo
        if intrinsics is None:
            height, width = photo.shape[-2:]
            focal = float(one.focal[0])
            intrinsics = [[focal, 0.0, width / 2], [0.0, focal, height / 2], [0.0, 0.0, 1.0]]
        camera = cameras.intrinsics_input(intrinsics, 1, one.vertices.device)[0]
        return _render.draw(photo, one.vertices + one.translation[:, None], one.faces, camera, one.look)


@dataclass(frozen=True, kw_only=True)
class MHRPoseResult(PoseMeshResult):
    """`PoseMeshResult` with the parameters of the MHR body model (SAM 3D Body).

    Attributes:
        global_rot: `[P, 3]` root rotation (euler angles, radians).
        body_pose: `[P, 133]` body pose parameters.
        hand_pose: `[P, 108]` hand pose parameters, left then right.
        scale_params: `[P, 28]` skeleton scale components.
        shape_params: `[P, 45]` identity shape components.
        expression_params: `[P, 72]` face expression components.
        model_params: `[P, 204]` the parameters the body model was posed with.
        joint_coords: `[P, J, 3]` skeleton joint positions.
        joint_rotations: `[P, J, 3, 3]` global joint rotations.
        hand_boxes: `[P, 2, 4]` boxes `(x0, y0, x1, y1)` of the left and right hand in input pixels.
        hands_used: `[P, 2]` bool: whether the hand decoder's result of the left / right hand was used.
    """

    global_rot: torch.Tensor
    body_pose: torch.Tensor
    hand_pose: torch.Tensor
    scale_params: torch.Tensor
    shape_params: torch.Tensor
    expression_params: torch.Tensor
    model_params: torch.Tensor
    joint_coords: torch.Tensor
    joint_rotations: torch.Tensor
    hand_boxes: torch.Tensor
    hands_used: torch.Tensor

    _per_instance: ClassVar[tuple[str, ...]] = (
        *PoseMeshResult._per_instance,  # noqa: SLF001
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


@dataclass(frozen=True, kw_only=True)
class SOMAPoseResult(PoseMeshResult):
    """`PoseMeshResult` with the parameters of the SOMA body model (GEM-X).

    Attributes:
        local_rotations: `[P, 77, 3, 3]` each keypoint joint's rotation relative to its parent and SOMA's reference
            pose; the first is the body's orientation in the camera frame.
        shape_params: `[P, 128]` identity coefficients.
        scale_params: `[P, 57]` skeleton scales: the global scale (always 1), then 56 bone scales.
    """

    local_rotations: torch.Tensor
    shape_params: torch.Tensor
    scale_params: torch.Tensor

    _per_instance: ClassVar[tuple[str, ...]] = (
        *PoseMeshResult._per_instance,  # noqa: SLF001
        "local_rotations",
        "shape_params",
        "scale_params",
    )


@dataclass(frozen=True, kw_only=True)
class GNMPoseResult(PoseMeshResult):
    """`PoseMeshResult` of a face with the parameters of Google's GNM head model (GNM Head).

    The head's own origin is the GNM model's (13 cm below the neck joint). The keypoints are 729 vertices of the mesh.

    Attributes:
        shape_params: `[P, 253]` coefficients of the head's shape.
        expression_params: `[P, 383]` coefficients of the facial expression.
        joint_coords: `[P, 4, 3]` neck, head, left and right eye joint, placed like `keypoints_3d`.
        local_rotations: `[P, 4, 3, 3]` rotation of each joint relative to the one before it (the head to the neck,
            the eyes to the head; the neck to the camera).
    """

    shape_params: torch.Tensor
    expression_params: torch.Tensor
    joint_coords: torch.Tensor
    local_rotations: torch.Tensor

    _per_instance: ClassVar[tuple[str, ...]] = (
        *PoseMeshResult._per_instance,  # noqa: SLF001
        "shape_params",
        "expression_params",
        "joint_coords",
        "local_rotations",
    )


# the result class of a model with outputs besides the 2D keypoints, by the label set of its keypoints
_RESULTS: dict[str, type[PoseResult]] = {
    "coco-wholebody-hand-21": HandPoseResult,
    "face-478": FaceMeshResult,
    "mhr-70": MHRPoseResult,
    "gnm-729": GNMPoseResult,
    "smpl-24": UncertainPose3DResult,
    "soma-77": SOMAPoseResult,
}


class PoseModel(core.Model):
    """A loaded pose estimator. Call it with an image (or a batch) and, for top-down models, the person boxes.

    3D models return `Pose3DResult`s: mesh recovery ones `PoseMeshResult`s (`MHRPoseResult`, `SOMAPoseResult`, for
    heads `GNMPoseResult`), NLF `UncertainPose3DResult`s; the MediaPipe models return `HandPoseResult`s and
    `FaceMeshResult`s.

    `module()` (portable) is the network on person crops: RGB `[B, 3, h, w]` in `[0, 1]` at the network size (e.g.
    256x192) -> heatmaps `[B, K, h / 4, w / 4]`; the cropping and the keypoint decoding are not part of it. Mesh
    models return their network's outputs instead (GEM-X: SOMA parameters, with CLIFF box features `[B, 3]` as a
    second input; SAM 3D Body: the backbone's crop features), the body model stays outside.

    Besides the attributes of `fastforks.Model`:

    Attributes:
        keypoint_names: Name of every keypoint (index = keypoint).
        skeleton: Limbs as pairs of keypoint indices.
        needs_boxes: Whether the model works on person boxes (top-down models).
        boxes_optional: Whether a top-down model called without boxes finds one face itself (GNM landmarks).
    """

    _list_images = 1
    _per_input = ("boxes", "intrinsics")

    _runner: Runner
    _extra: Mapping[str, tuple[int, ...]]  # per-person shapes of the outputs besides the keypoint ones

    def __init__(self, runner: Runner, backend: Backend, options: Mapping[str, Any]) -> None:
        """Wrap a runner (built by `load`)."""
        super().__init__(runner, backend, options)
        names = self.variant.output_info["label_set"]
        self.keypoint_names = label_set(names)
        self.skeleton = SKELETONS[names]  # a new label set comes with its limbs
        self._result_type = _RESULTS[names] if runner.extra_shapes else PoseResult  # a new kind: with its class
        self.needs_boxes = runner.needs_boxes
        self.boxes_optional = runner.locates
        self._extra = runner.extra_shapes

    def example_inputs(
        self, height: int | None = None, width: int | None = None, *, batch: int = 1
    ) -> tuple[torch.Tensor, ...]:
        """Example crops for `module()`, plus the runner's further inputs (`example_extras`: GEM-X's CLIFF features)."""
        crops = super().example_inputs(height, width, batch=batch)
        extras = getattr(self._runner, "example_extras", None)
        return crops if extras is None else (*crops, *extras(crops[0]))

    def __call__(
        self,
        image: ImageLike,
        *,
        boxes: BoxesLike | Sequence[BoxesLike] | None = None,
        intrinsics: ArrayLike | None = None,
    ) -> PoseResult | list[PoseResult]:
        """Estimate the keypoints of the people in an image.

        Args:
            image: Image (path, PIL, numpy HWC / BHWC, or torch CHW / BCHW; see `fastforks._core.image`).
            boxes: Top-down models: one box per person, `[P, 4]` `(x0, y0, x1, y1)` in input pixels (a tensor, array,
                list, or a `fastforks.detection` result); a batch takes a list with one per image. `[]` (no people)
                gives an empty result. Without them the GNM landmark models look for one face (`boxes_optional`).
            intrinsics: The camera of 3D models that place people in it (SAM 3D Body, GEM-X, NLF, GNM Head): `[3, 3]`
                pixel matrix `[[fx, s, cx], [0, fy, cy], [0, 0, 1]]` (OpenCV), one for all images, or `[B, 3, 3]`
                one per image of a batch (a list of images takes a list). `None`: the model's default camera (see its
                card).

        Returns:
            One `PoseResult` (the people in box order); a batch (BHWC / BCHW) gives a list with one per image.

        Raises:
            InputError: Unsupported image, missing, malformed or flipped boxes, boxes for a model that finds the
                people itself, or invalid intrinsics or intrinsics for a model that takes none.
        """
        x = to_rgb_batch(image, self._device, keep_uint8=self._runner.uint8_input)
        batch = is_batch(image)
        per_image = self._boxes(boxes, x, batch=batch)
        cams = self._intrinsics(intrinsics, x.shape[0])
        if self._runner.batch == 1 or x.shape[0] == 1:
            outs = [
                self._raw(x[i : i + 1], b, intrinsics=None if cams is None else cams[i])
                for i, b in enumerate(per_image)
            ]
        elif not self.needs_boxes:
            outs = self._raw_images(x)
        else:
            outs = self._raw_batch(x, per_image, cams)
        results = [self._result(out, b) for out, b in zip(outs, per_image, strict=True)]
        return results if batch else results[0]

    def _intrinsics(self, k: ArrayLike | None, n: int) -> torch.Tensor | None:
        """The checked cameras `[n, 3, 3]` of a call (NumPy for an array runner), or `None` for the default."""
        if k is None:
            return None
        if not self._runner.takes_intrinsics:
            msg = f"{self.variant.ref} does not use camera intrinsics; call it without them"
            raise InputError(msg)
        return cameras.intrinsics_input(k, n, self._device)

    def _boxes(self, boxes: Any, x: torch.Tensor, *, batch: bool) -> list[torch.Tensor | None]:  # noqa: ANN401
        n = x.shape[0]
        if not self.needs_boxes:
            if boxes is not None:
                msg = f"{self.variant.ref} finds the people itself; it takes no boxes"
                raise InputError(msg)
            return [None] * n
        if boxes is None and self.boxes_optional:
            with self._session():
                return [cast("Any", self._runner).locate(x[i : i + 1]) for i in range(n)]
        if boxes is None:
            msg = (
                f"{self.variant.ref} is a top-down model: pass boxes=[P, 4] person boxes (x0, y0, x1, y1), e.g. "
                "from fastforks.detection (the person class) or ground truth; faces: pose.load('yunet-n')(image).boxes"
            )
            raise InputError(msg)
        # Small images can legitimately have boxes spanning a single pixel.
        check = min(x.shape[-2:]) >= 32  # noqa: PLR2004
        if not batch:
            return [_boxes_tensor(boxes, self._device, check_fractions=check)]
        if isinstance(boxes, Instances | np.ndarray) or arrays.is_tensor(boxes) or not isinstance(boxes, Sequence):
            msg = f"a batch of {n} images takes a list of {n} box arrays (one per image), got {type(boxes).__name__}"
            raise InputError(msg)
        if len(boxes) != n:
            msg = f"a batch of {n} images takes {n} box arrays, got {len(boxes)}"
            raise InputError(msg)
        if n > 1 and self._device is not arrays.HOST and self._device.type == "cuda":
            coords = [b.boxes if isinstance(b, Instances) else b for b in boxes]
            if all(_cuda_boxes(b, self._device) for b in coords):
                return _checked_batch(coords, check_fractions=check)
        return [_boxes_tensor(b, self._device, check_fractions=check) for b in boxes]

    def _empty(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        k = len(self.keypoint_names)
        shapes: dict[str, tuple[int, ...]] = {"keypoints": (k, 2), "keypoint_scores": (k,), "scores": (), **self._extra}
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
        self,
        x: torch.Tensor,
        boxes: torch.Tensor | None,
        *,
        intrinsics: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if boxes is not None and boxes.shape[0] == 0:
            return self._empty(x)
        with self._session():
            if intrinsics is None:
                return self._runner(x, boxes)
            return self._runner(x, boxes, intrinsics=intrinsics)  # ty: ignore[unknown-argument] - `takes_intrinsics`

    def _raw_images(self, x: torch.Tensor) -> list[dict[str, torch.Tensor]]:
        """A one-stage runner on a batch: `batch` images per `estimate_batch` call (`None`: as `batch_pixels` allow)."""

        def run(part: slice) -> list[dict[str, torch.Tensor]]:
            chunk = x[part]
            return self._runner.estimate_batch(chunk, cast("list[torch.Tensor]", [None] * chunk.shape[0]))

        with self._session():
            return [out for part in self._steps(run, x.shape, self._runner.batch) for out in part]

    def _raw_batch(
        self, x: torch.Tensor, boxes: list[torch.Tensor | None], cams: torch.Tensor | None = None
    ) -> list[dict[str, torch.Tensor]]:
        """A top-down runner on a batch: the images with people in groups of up to its `group` boxes, one call each."""
        outs: list[dict[str, torch.Tensor]] = [{} for _ in boxes]
        groups: list[list[int]] = []
        total = limit = self._runner.group
        for i, b in enumerate(boxes):
            assert b is not None  # noqa: S101 - top-down: `_boxes` gave one tensor per image
            if not b.shape[0]:
                outs[i] = self._empty(x)
                continue
            if total + b.shape[0] > limit:
                groups.append([])
                total = 0
            groups[-1].append(i)
            total += b.shape[0]
        for g in groups:
            with self._session():
                selected = [cast("torch.Tensor", boxes[i]) for i in g]
                camera = {} if cams is None else {"intrinsics": cams[g]}  # `takes_intrinsics` runners only
                if g[-1] - g[0] + 1 == len(g):
                    got = self._runner.estimate_batch(x[g[0] : g[-1] + 1], selected, **camera)
                elif isinstance(self._runner, TopDown) and not self._arrays and not hasattr(self._runner, "_ff_eager"):
                    # Crop original frames directly. A compiled runner would specialize on each index list.
                    got = self._runner.estimate_batch(x, selected, indices=g)
                else:
                    got = self._runner.estimate_batch(x[g], selected, **camera)
            for i, out in zip(g, got, strict=True):
                outs[i] = out
        return outs

    def _result(self, out: dict[str, torch.Tensor], boxes: torch.Tensor | None) -> PoseResult:
        k = len(self.keypoint_names)
        p = out["keypoints"].shape[0]
        shapes = {"keypoints": (p, k, 2), "keypoint_scores": (p, k), "boxes": (p, 4), "scores": (p,)}
        shapes |= {name: (p, *shape) for name, shape in self._extra.items()}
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
        fields |= {name: out[name] for name in self._extra}
        if isinstance(self._runner, MeshRunner):
            fields["faces"] = _copy(self._runner.faces)  # the result owns its arrays
            fields["look"] = self._runner.look
        return self._result_type(**fields)


def _copy(boxes: Any) -> Any:  # noqa: ANN401 - tensor or array
    return boxes.copy() if isinstance(boxes, np.ndarray) else boxes.clone()


_BOX_LIMIT = 1e18  # far beyond any image; crop centres, padded sizes and areas stay finite in float32


def _boxes_tensor(value: Any, device: torch.device, *, check_fractions: bool = False) -> torch.Tensor:  # noqa: ANN401
    """Person boxes -> `[P, 4]` float32 on `device` (a NumPy array on `arrays.HOST`: no torch).

    Raises:
        InputError: Not a finite real `[P, 4]` array, or a flipped box (`x1 < x0` or `y1 < y0`).
    """
    if isinstance(value, Instances):
        value = value.boxes
    host = device is arrays.HOST
    if not host and device.type == "cuda" and _cuda_boxes(value, device) and value.numel():
        # Keep the checked coordinates on device. The host copy is only for synchronous input errors.
        boxes = value.detach().clone(memory_format=torch.contiguous_format)
        _validate_boxes(arrays.to_numpy(boxes), check_fractions=check_fractions)
        return boxes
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
    _validate_boxes(t, check_fractions=check_fractions)
    return cast("torch.Tensor", t) if host else to_device(torch.from_numpy(t), device)


def _cuda_boxes(value: Any, device: torch.device) -> bool:  # noqa: ANN401 - a public box argument
    return (
        isinstance(value, torch.Tensor)
        and value.device == device
        and value.layout == torch.strided
        and value.dtype == torch.float32
        and value.ndim == 2  # noqa: PLR2004 - one row per person
        and value.shape[1] == 4  # noqa: PLR2004 - xyxy
    )


def _checked_batch(boxes: list[torch.Tensor], *, check_fractions: bool) -> list[torch.Tensor | None]:
    """Validate device boxes in one host transfer, preserving per-image errors and fraction warnings."""
    packed = torch.cat(boxes).detach()
    host = arrays.to_numpy(packed)
    counts = [len(b) for b in boxes]
    start = 0
    for count in counts:
        if count:
            _validate_boxes(host[start : start + count], check_fractions=check_fractions)
        start += count
    return list(packed.split(counts))


def _validate_boxes(t: np.ndarray, *, check_fractions: bool) -> None:
    """Check one nonempty float32 box array on the host."""
    if not (np.abs(t) < _BOX_LIMIT).all():  # NaN compares false
        msg = f"boxes has non-finite values or values beyond +-{_BOX_LIMIT:g} (padding the crop would overflow)"
        raise InputError(msg)
    if bad := np.flatnonzero((t[:, 2] < t[:, 0]) | (t[:, 3] < t[:, 1])).tolist():
        msg = f"boxes are (x0, y0, x1, y1) with x1 >= x0 and y1 >= y0; box {bad[0]} is {t[bad[0]].tolist()}"
        raise InputError(msg)
    # Check while the coordinates are still on the host. A min/max on the uploaded tensor syncs CUDA twice.
    if check_fractions and np.abs(t).max() <= 1:
        warnings.warn(
            "all boxes are <= 1: they are pixels of the image, not fractions (multiply by the width / height)",
            stacklevel=6,
        )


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
