"""GNM Prediction's head mesh network and the GNM head model on Apple MLX: NumPy in and out, no torch."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.labels import label_set
from fastforks.pose._render import MeshLook
from fastforks.pose._runner import MeshRunner
from fastforks.pose.models.gnm_landmarks.host import crop, regions
from fastforks.pose.models.gnm_landmarks.mlx import network
from fastforks.pose.models.gnm_landmarks.params import (
    EXPRESSION,
    FOCAL_UNIT,
    IDENTITY,
    JOINTS,
    LANDMARKS,
    VERTICES,
    Params,
)

from . import host

if TYPE_CHECKING:
    from fastforks._core.mlx import mx
    from fastforks.pose._runner import Context

HEAD_LAYOUT = "gnm-body-v1"
_BASES = ("vertex_identity_basis", "expression_basis", "pose_correctives_regressor")


class MlxPortable(MeshRunner):
    """GMR in MLX operations; float16: the network and the head model's offset tables, as the torch runner."""

    arrays = "numpy"
    dtypes = ("float32", "float16")
    Params = Params
    takes_intrinsics = True
    extra_shapes = {  # noqa: RUF012 - as the base class's
        "keypoints_3d": (LANDMARKS, 3),
        "translation": (3,),
        "focal": (),
        "vertices": (VERTICES, 3),
        "shape_params": (IDENTITY,),
        "expression_params": (EXPRESSION,),
        "joint_coords": (JOINTS, 3),
        "local_rotations": (JOINTS, 3, 3),
    }

    def __init__(self, ctx: Context) -> None:
        """The network and the head model from the conversion cache."""
        super().__init__(ctx)
        from fastforks._core.mlx import converted  # noqa: PLC0415 - imports mlx

        path = ctx.weights()[1]

        def build() -> dict[str, mx.array]:
            from fastforks._core.mlx import mx  # noqa: PLC0415

            with np.load(path, allow_pickle=False) as z:
                tables = {
                    "offsets": np.concatenate([z[name].reshape(len(z[name]), -1) for name in _BASES]),
                    "template": z["template_vertex_positions"],
                    "joints": z["template_joint_positions"].reshape(-1),
                    "joint_offsets": z["joint_identity_basis"].reshape(IDENTITY, -1),
                    "skinning": z["skinning_weights"].T,
                }
                out = {k: mx.array(np.ascontiguousarray(v, np.float32)) for k, v in tables.items()}
                return out | {"faces": mx.array(z["triangles"].astype(np.int32))}

        self.net = network(ctx)
        self.body = converted(ctx, HEAD_LAYOUT, build, weights=1, dtype=ctx.dtype, fp32=lambda k: k != "offsets")
        self.rest = {k: np.array(self.body.pop(k)) for k in ("joints", "joint_offsets")}
        self.faces = np.array(self.body.pop("faces")).astype(np.int64)  # ty: ignore[invalid-assignment] - an array runner: NumPy
        self.look = MeshLook(*host.look(path))  # ty: ignore[invalid-argument-type] - NumPy fields
        names = label_set(ctx.variant.output_info["label_set"])
        self.landmarks = np.array([int(n.rpartition("-")[2]) for n in names])

    def head(self, identity: np.ndarray, expression: np.ndarray, turns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """`head.Head`: the vertices `[P, V, 3]` and joints `[P, 4, 3]` of posed heads."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        people, b = len(identity), self.body
        bend = (turns - np.eye(3, dtype=np.float32)).reshape(people, -1)
        weights = mx.array(np.concatenate((identity, expression, bend), 1)).astype(b["offsets"].dtype)
        rest = (weights @ b["offsets"]).astype(mx.float32).reshape(people, -1, 3) + b["template"]
        joints = (identity @ self.rest["joint_offsets"] + self.rest["joints"]).reshape(people, -1, 3)
        turn, place, shift = host.skinning(turns, joints)
        # skin: sum over joints of w (R x + t)
        blended = (b["skinning"] @ mx.array(turn.reshape(people, JOINTS, 9))).reshape(people, -1, 3, 3)
        return np.array((blended @ rest[..., None])[..., 0] + b["skinning"] @ mx.array(shift)), place

    def __call__(  # ty: ignore[invalid-method-override] - an array runner
        self, image: np.ndarray, boxes: np.ndarray | None, intrinsics: np.ndarray | None = None
    ) -> dict[str, np.ndarray]:
        """Head meshes of the faces in `boxes`; every score is 1 (the network predicts no confidence)."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.pose.models.gnm_landmarks.mlx_net import camera_features  # noqa: PLC0415

        assert boxes is not None  # noqa: S101 - the task API checks top-down calls
        side, people = self.ctx.params.size, len(boxes)
        camera = host.default_camera(*image.shape[-2:]) if intrinsics is None else intrinsics.astype(np.float32)
        centre, size = regions(boxes.astype(np.float32))
        cameras = np.tile(camera.reshape(1, 3, 3), (people, 1, 1))
        cameras[:, :2, 2] -= centre - size / 2
        cameras[:, :2] *= (side / size[:, 0])[:, None, None]
        crops = crop(image, centre, size, side, replicate=True)
        out = self.net(crops, mx.array(camera_features(cameras, side)))
        cuts = np.cumsum((6 * JOINTS, 3, IDENTITY))
        turns, raw, identity, expression = np.split(out, cuts, -1)
        focal = cameras[:, [0, 1], [0, 1]]
        inverse = np.maximum(np.logaddexp(raw[:, 2:], np.float32(0)), np.float32(1.1920929e-07))  # softplus
        depth = focal[:, :1] * np.float32(FOCAL_UNIT) / inverse
        place = (raw[:, :2] + np.float32(side / 2) - cameras[:, :2, 2]) / focal * depth
        translation = np.concatenate((place, depth), 1)
        turns = host.rotations(turns)
        vertices, joints = self.head(identity, expression, turns)
        points = vertices[:, self.landmarks]
        seen = (points + translation[:, None]) @ camera.reshape(3, 3).T
        return {
            "keypoints": seen[..., :2] / seen[..., 2:],
            "keypoint_scores": np.ones(points.shape[:2], np.float32),
            "scores": np.ones(people, np.float32),
            "keypoints_3d": points,
            "translation": translation,
            "focal": np.full(people, camera.reshape(3, 3)[0, 0], np.float32),
            "vertices": vertices,
            "shape_params": np.ascontiguousarray(identity),
            "expression_params": np.ascontiguousarray(expression),
            "joint_coords": joints,
            "local_rotations": turns,
        }


RUNNERS = {"portable_mlx": MlxPortable}
