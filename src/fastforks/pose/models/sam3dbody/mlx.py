"""SAM 3D Body on Apple MLX: NumPy in and out, no torch on a warm conversion cache.

An array runner (`Runner.arrays = "numpy"`): the networks are `mlx_net`, the rig, the body model and the camera
`host` (NumPy), and the pipeline here is `pipeline.Estimator` on NumPy arrays (its docstring describes the steps).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from fastforks._core.preprocess import IMAGENET_MEAN, IMAGENET_STD
from fastforks.pose._runner import MeshRunner
from fastforks.shared.topdown import host as topdown

from . import host
from .params import (
    ASPECT,
    BODY_PADDING,
    CHUNK,
    CROP_EDGE,
    ELBOWS,
    GRID,
    HAND_CONT,
    HAND_FACTOR,
    HAND_PADDING,
    HAND_PIXELS,
    HAND_SHAPE,
    HAND_WRISTS,
    INVALID,
    KEYPOINTS,
    LEFT_SCALE,
    LEFT_WRIST,
    LOWARMS,
    MIN_SIDE,
    RIGHT_SCALE,
    RIGHT_WRIST,
    SHARED_SCALE,
    SIZE,
    TWISTS,
    WRIST_ANGLE,
    WRIST_DISTANCE,
    WRIST_PARAMS,
    mesh_shapes,
)

if TYPE_CHECKING:
    from fastforks.pose._runner import Context

MHR_LAYOUT = "mhr-v2"  # v2: the pose correctives' output layer as `host._BlockLayer.tables()` (17 MB, not 660)
_MHR = ("character_torch.", "face_expressions_model.shape_vectors", "pose_correctives_model.")
_MHR_DENSE = "pose_correctives_model.pose_dirs_predictor.2.weight"
_PREVIOUS = ("pose_raw", "shape", "scale", "hand", "face", "camera")


class Region(NamedTuple):
    """Square crops of an image."""

    centre: np.ndarray  # [P, 2]
    side: np.ndarray  # [P]
    affine: np.ndarray  # [P, 2, 3]: image -> crop pixels


def region(boxes: np.ndarray, padding: float) -> Region:
    """`pipeline.region`."""
    centre = (boxes[:, :2] + boxes[:, 2:]) * np.float32(0.5)
    wh = (boxes[:, 2:] - boxes[:, :2]) * np.float32(padding)
    side = np.maximum(np.maximum(wh[:, 1], wh[:, 0] / np.float32(ASPECT)), np.float32(MIN_SIDE))
    s = np.float32(SIZE) / side
    affine = np.zeros((boxes.shape[0], 2, 3), np.float32)
    affine[:, 0, 0] = affine[:, 1, 1] = s
    affine[:, :, 2] = np.float32(SIZE / 2) - s[:, None] * centre
    return Region(centre, side, affine)


def _cells() -> np.ndarray:
    """The crop pixel of every feature cell: an antialiased bilinear resize of the pixel ramp from 512 to 32."""
    step = SIZE / GRID
    centre = (np.arange(GRID) + 0.5) * step - 0.5
    pixel = np.arange(SIZE)
    weight = np.maximum(1 - np.abs(pixel - centre[:, None]) / step, 0)
    return ((weight @ pixel) / weight.sum(1)).astype(np.float32)


def rays(intrinsics: np.ndarray, where: Region) -> tuple[np.ndarray, np.ndarray]:
    """`pipeline.rays`."""
    cells = _cells()
    out = []
    for axis in (0, 1):
        pixel = (cells - where.affine[:, axis, 2:]) / where.affine[:, axis, axis, None]
        out.append((pixel - intrinsics[axis, 2]) / intrinsics[axis, axis])
    p = where.side.shape[0]
    x = np.broadcast_to(out[0][:, None, :], (p, GRID, GRID))
    y = np.broadcast_to(out[1][:, :, None], (p, GRID, GRID))
    offset = where.centre - intrinsics[:2, 2]
    condition = np.concatenate((offset, where.side[:, None]), 1) / intrinsics[0, 0]
    return np.stack((x, y), 1), condition


class MlxPortable(MeshRunner):
    """Apple MLX. float16: the backbone's weights and activations; the decoders and the body model stay float32."""

    takes_intrinsics = True

    dtypes = ("float32", "float16")
    arrays = "numpy"

    def __init__(self, ctx: Context) -> None:
        """The networks and the body model from the conversion cache."""
        super().__init__(ctx)
        from fastforks._core.mlx import converted  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415

        arrays = mlx_net.load_arrays(ctx)

        def build() -> dict[str, Any]:
            from fastforks._core.mlx import mx  # noqa: PLC0415

            sd = ctx.state_dict(1, strip="")  # converting imports torch
            dense = _MHR_DENSE
            out = {
                k: mx.array(np.ascontiguousarray(v.numpy())) for k, v in sd.items() if k.startswith(_MHR) and k != dense
            }
            tables = host._BlockLayer(sd[dense].numpy()).tables()  # noqa: SLF001 - the same layer, prepared once
            return out | {host.POSE_DIRS + k: mx.array(v) for k, v in tables.items()}

        body_model = converted(ctx, MHR_LAYOUT, build, weights=1)
        # views of the MLX buffers (unified memory), not copies; the 660 MB pose correctives keep their nonzero blocks
        mhr = host.MHR({k: np.asarray(v) for k, v in body_model.items()})
        self.backbone = mlx_net.Backbone(arrays, ctx.dtype)
        self.decoders = mlx_net.Decoders(arrays)
        heads = {}
        for hand, name in ((False, "head_pose."), (True, "head_pose_hand.")):
            tables = {k[len(name) :]: np.array(v) for k, v in arrays.items() if k.startswith(name) and "proj" not in k}
            heads[hand] = tables
        self.head = heads[False]
        self.rigs = {hand: host.Rig(heads[hand], mhr, hand=hand) for hand in (False, True)}
        self.mean = np.array(IMAGENET_MEAN, np.float32).reshape(1, 3, 1, 1)
        self.std = np.array(IMAGENET_STD, np.float32).reshape(1, 3, 1, 1)
        self.faces = mhr.faces  # ty: ignore[invalid-assignment] - an array runner: NumPy where the base is torch-typed
        self.extra_shapes = mesh_shapes(mhr.base_shape.shape[0], mhr.offsets.shape[0])

    def features(self, image: np.ndarray, where: Region) -> Any:  # noqa: ANN401 - an MLX array
        """Backbone tokens `[P, 1024, 1280]` of the crops of `image` (without the "no mask" embedding)."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        side = np.repeat(where.side[:, None], 2, 1)
        pixels = topdown.crop_mlx(image, where.centre, side, SIZE, SIZE)
        x = (pixels / np.float32(255) - self.mean) / self.std
        dtype = getattr(mx, self.ctx.dtype)
        out = [
            self.backbone(mx.array(np.ascontiguousarray(x[s : s + CHUNK])).astype(dtype))
            for s in range(0, x.shape[0], CHUNK)
        ]
        return out[0] if len(out) == 1 else mx.concatenate(out)

    def decode(  # noqa: PLR0913 - one decoder pass: its inputs
        self,
        features: Any,  # noqa: ANN401 - an MLX array
        where: Region,
        intrinsics: np.ndarray,
        keypoints: np.ndarray | None = None,
        previous: np.ndarray | None = None,
        *,
        hand: bool = False,
    ) -> dict[str, np.ndarray]:
        """`pipeline.Estimator.decode`."""
        rig = self.rigs[hand]
        p = features.shape[0]
        if keypoints is None:
            keypoints = np.zeros((p, 1, 3), np.float32)
            keypoints[..., 2] = INVALID
        view, condition = rays(intrinsics, where)
        intr = np.broadcast_to(intrinsics, (p, 3, 3))

        def predict(raw: np.ndarray, camera: np.ndarray) -> dict[str, np.ndarray]:
            parts = rig.split(raw)
            posed = rig.pose(parts)
            seen = host.project(
                posed["keypoints_3d"],
                camera,
                intr,
                where.centre,
                where.side,
                where.affine,
                factor=HAND_FACTOR if hand else 1.0,
                crop=SIZE,
            )
            return {**parts, **posed, **seen, "camera": camera}

        tokens, out = self.decoders.run(features, view, condition, keypoints, predict, previous, hand=hand)
        out["hand_box"] = self.decoders.hand_boxes(tokens)
        return out

    def __call__(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self, image: np.ndarray, boxes: np.ndarray | None, intrinsics: np.ndarray | None = None
    ) -> dict[str, np.ndarray]:
        """Meshes and keypoints of the people in `boxes`; every score is 1 (the network predicts no confidence)."""
        assert boxes is not None  # noqa: S101 - the task API checks top-down calls
        boxes = boxes.astype(np.float32)
        out = self.estimate(image, boxes, intrinsics)
        people = boxes.shape[0]
        out["keypoint_scores"] = np.ones((people, KEYPOINTS), np.float32)
        out["scores"] = np.ones(people, np.float32)
        return out

    def estimate(
        self, image: np.ndarray, boxes: np.ndarray, intrinsics: np.ndarray | None = None
    ) -> dict[str, np.ndarray]:
        """`pipeline.Estimator.__call__`."""
        height, width = image.shape[-2:]
        if intrinsics is None:
            focal = math.hypot(height, width)
            intrinsics = np.array(((focal, 0.0, width / 2), (0.0, focal, height / 2), (0.0, 0.0, 1.0)), np.float32)
            flipped = intrinsics
        else:
            intrinsics = np.asarray(intrinsics, np.float32)
            flipped = host.mirrored_camera(intrinsics, width)
        where = region(boxes, BODY_PADDING)
        features = self.features(image, where)
        first = self.decode(features, where, intrinsics)

        # the hand boxes of the first pass, as squares in the image
        found = first["hand_box"] * np.float32(SIZE)
        scale = where.affine[:, 0, 0, None, None]
        centre = (found[..., :2] - where.affine[:, None, :, 2]) / scale
        side = found[..., 2:].max(-1, keepdims=True) / scale
        squares = np.concatenate((centre - side / 2, centre + side / 2), -1)  # [P, left / right, 4]
        left, right = squares[:, 0], squares[:, 1]
        mirrored = np.stack((width - left[:, 2] - 1, left[:, 1], width - left[:, 0] - 1, left[:, 3]), 1)
        hands = []
        for picture, box, camera in (
            (np.ascontiguousarray(image[..., ::-1]), mirrored, flipped),
            (image, right, intrinsics),
        ):
            at = region(box, HAND_PADDING)
            hands.append((at, self.decode(self.features(picture, at), at, camera, hand=True)))
        (left_at, lhand), (right_at, rhand) = hands
        self._unmirror(lhand)
        left_centre = np.stack((width - left_at.centre[:, 0] - 1, left_at.centre[:, 1]), 1)
        left_at = left_at._replace(centre=left_centre)

        wrist_before = self._local_wrists(first["body_pose"])
        accepted = (
            host.angle_between(wrist_before, self._fused_wrists(first["joint_rotations"], lhand, rhand)) < WRIST_ANGLE
        )
        accepted &= np.stack((left_at.side, right_at.side), 1) > HAND_PIXELS
        accepted &= np.stack([np.abs(h["keypoints_crop"]).max((1, 2)) < CROP_EDGE for h in (lhand, rhand)], 1)
        wrists = np.stack((lhand["keypoints_2d"][:, RIGHT_WRIST], rhand["keypoints_2d"][:, RIGHT_WRIST]), 1)
        wrists[:, 0, 0] = width - wrists[:, 0, 0] - 1
        body_wrists = first["keypoints_2d"][:, [LEFT_WRIST, RIGHT_WRIST]]
        distance = np.linalg.norm(wrists - body_wrists, axis=-1)
        distance /= np.stack((right_at.side, left_at.side), 1)  # crossed, as the reference
        accepted &= distance < WRIST_DISTANCE

        out = self._prompted(features, where, intrinsics, first, wrists, accepted)
        self._merge(out, lhand, rhand, wrist_before, accepted)

        final = self.rigs[False].pose(out, mesh=True)
        translation = out["translation"]
        points = final["keypoints_3d"] + translation[:, None]
        sides = np.stack((left_at.side, right_at.side), 1)[..., None]
        centres = np.stack((left_at.centre, right_at.centre), 1)
        return {
            "keypoints": host.pixels(points, intrinsics),
            "keypoints_3d": final["keypoints_3d"],
            "vertices": final["vertices"],
            "translation": translation,
            "focal": np.array(out["focal"], np.float32),
            "global_rot": out["global_rot"],
            "body_pose": out["body_pose"],
            "hand_pose": out["hand"],
            "scale_params": out["scale"],
            "shape_params": out["shape"],
            "expression_params": out["face"],
            "model_params": final["model_params"],
            "joint_coords": final["joint_coords"],
            "joint_rotations": final["joint_rotations"],
            "hand_boxes": np.concatenate((centres - sides / 2, centres + sides / 2), -1),
            "hands_used": accepted,
        }

    def _unmirror(self, hand: dict[str, np.ndarray]) -> None:
        """`pipeline.Estimator._unmirror`."""
        head = self.head
        scale = hand["scale"].copy()
        scale[:, LEFT_SCALE] = (
            head["scale_mean"][RIGHT_SCALE]
            + head["scale_comps"][RIGHT_SCALE, RIGHT_SCALE] * scale[:, RIGHT_SCALE]
            - head["scale_mean"][LEFT_SCALE]
        ) / head["scale_comps"][LEFT_SCALE, LEFT_SCALE]
        hand["scale"] = scale
        rotations = hand["joint_rotations"].copy()
        left, right = HAND_WRISTS
        rotations[:, left] = rotations[:, right]
        rotations[:, left, 1:] *= -1
        hand["joint_rotations"] = rotations
        pose = hand["hand"].copy()
        pose[:, :HAND_CONT] = pose[:, HAND_CONT:]
        hand["hand"] = pose

    @staticmethod
    def _local_wrists(body_pose: np.ndarray) -> np.ndarray:
        """`pipeline.Estimator._local_wrists`."""
        return host.matrix_xzy(body_pose[:, list(WRIST_PARAMS)].reshape(-1, 2, 3))

    def _fused_wrists(
        self, joint_rotations: np.ndarray, lhand: dict[str, np.ndarray], rhand: dict[str, np.ndarray]
    ) -> np.ndarray:
        """`pipeline.Estimator._fused_wrists`."""
        zero = joint_rotations[:, list(LOWARMS)] @ self.head["joint_rotation"][list(TWISTS)]
        left, right = HAND_WRISTS
        wanted = np.stack((lhand["joint_rotations"][:, left], rhand["joint_rotations"][:, right]), 1)
        return zero.swapaxes(-1, -2) @ wanted

    def _prompted(  # noqa: PLR0913, PLR0917 - what the first pass and the hands found
        self,
        features: Any,  # noqa: ANN401 - an MLX array
        where: Region,
        intrinsics: np.ndarray,
        first: dict[str, np.ndarray],
        wrists: np.ndarray,
        accepted: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """`pipeline.Estimator._prompted`."""
        elbows = first["keypoints_2d"][:, list(ELBOWS)]
        points = np.stack((wrists[:, 1], wrists[:, 0], elbows[:, 1], elbows[:, 0]), 1)  # [P, 4, 2]
        points = np.concatenate((points, np.ones_like(points[..., :1])), -1) @ where.affine.transpose(0, 2, 1)
        points = points / np.float32(SIZE) - np.float32(0.5)
        labels = np.array((RIGHT_WRIST, LEFT_WRIST, ELBOWS[1], ELBOWS[0]), np.float32)
        use = accepted[:, [1, 0, 1, 0]]
        inside = np.abs(points) < CROP_EDGE
        label = np.broadcast_to(labels, points.shape[:2])[..., None]
        prompt = np.concatenate((np.clip(points + np.float32(0.5), 0, 1), label), -1)
        if points.shape[0] > 1:  # a batch keeps four prompts a person; unusable ones become the dummy
            dummy = np.array((0.0, 0.0, INVALID), np.float32)
            valid = (np.abs(points) <= CROP_EDGE).all(-1) & use
            prompt = np.where(valid[..., None], prompt, dummy)
        else:
            prompt = prompt[:, inside.all(-1)[0] & use[0]]
            if not prompt.shape[1]:
                return first
        previous = np.concatenate([first[k] for k in _PREVIOUS], 1)
        return self.decode(features, where, intrinsics, prompt, previous)

    def _merge(
        self,
        out: dict[str, np.ndarray],
        lhand: dict[str, np.ndarray],
        rhand: dict[str, np.ndarray],
        wrist_before: np.ndarray,
        accepted: np.ndarray,
    ) -> None:
        """`pipeline.Estimator._merge`."""
        half = HAND_CONT
        hands = np.concatenate((lhand["hand"][:, :half], rhand["hand"][:, half:]), 1)
        scale = out["scale"].copy()
        scale[:, LEFT_SCALE] = lhand["scale"][:, LEFT_SCALE]
        scale[:, RIGHT_SCALE] = rhand["scale"][:, RIGHT_SCALE]
        shape = out["shape"].copy()
        shape[:, HAND_SHAPE:] = (lhand["shape"][:, HAND_SHAPE:] + rhand["shape"][:, HAND_SHAPE:]) / 2
        scale[:, SHARED_SCALE:] = (lhand["scale"][:, SHARED_SCALE:] + rhand["scale"][:, SHARED_SCALE:]) / 2
        posed = self.rigs[False].pose({**out, "hand": hands, "scale": scale, "shape": shape})
        wrist = self._fused_wrists(posed["joint_rotations"], lhand, rhand)
        angles = host.fix_wrist(host.angles_xzy(wrist))
        valid = (host.angle_between(wrist_before, wrist) < WRIST_ANGLE) & accepted  # [P, left / right]

        pose = out["body_pose"].copy()
        index = list(WRIST_PARAMS)
        pose[:, index] = np.where(valid[..., None], angles, pose[:, index].reshape(-1, 2, 3)).reshape(-1, 6)
        both = out["hand"].reshape(-1, 2, half)
        merged = np.where(valid[..., None], hands.reshape(-1, 2, half), both).reshape(-1, 2 * half)
        new_scale = out["scale"].copy()
        for side, i in enumerate((LEFT_SCALE, RIGHT_SCALE)):
            new_scale[:, i] = np.where(valid[:, side], scale[:, i], new_scale[:, i])
        count = valid.sum(1, keepdims=True).astype(np.float32)
        new_shape = out["shape"].copy()
        for target, key, start in ((new_scale, "scale", SHARED_SCALE), (new_shape, "shape", HAND_SHAPE)):
            mixed = lhand[key][:, start:] * valid[:, :1] + rhand[key][:, start:] * valid[:, 1:]
            target[:, start:] = np.where(count > 0, mixed / (count + np.float32(1e-8)), target[:, start:])
        out.update(body_pose=pose, hand=merged, scale=new_scale, shape=new_shape)


RUNNERS = {"portable_mlx": MlxPortable}
