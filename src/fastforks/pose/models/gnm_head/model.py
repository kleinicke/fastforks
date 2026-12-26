"""GNM Prediction's head mesh network (GMR): a face box -> the parameters of Google's GNM head model and its mesh.

The network sees a square crop of the face and the crop's camera; `head.Head` turns its parameters into the mesh.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fastforks._core.labels import label_set
from fastforks._core.runner import host
from fastforks.pose._runner import Forward, MeshRunner, Runner
from fastforks.pose.models.gnm_landmarks.crop import crop, regions
from fastforks.pose.models.gnm_landmarks.net import camera_features
from fastforks.pose.models.gnm_landmarks.params import (
    DEFAULT_FOV,
    EXPRESSION,
    FOCAL_UNIT,
    IDENTITY,
    JOINTS,
    LANDMARKS,
    VERTICES,
    Params,
)
from fastforks.pose.models.gnm_landmarks.runner import Network

from .head import Head, look

if TYPE_CHECKING:
    from fastforks.pose._runner import Context


def _rotations(x: torch.Tensor) -> torch.Tensor:
    """6D rotations `[B, J * 6]` -> `[B, J, 3, 3]`, the axes as columns' transposes (rows x, y, z)."""
    a, b = x.unflatten(-1, (-1, 6)).split(3, -1)
    first = F.normalize(a, dim=-1, eps=1e-7)
    last = F.normalize(torch.linalg.cross(first, b), dim=-1, eps=1e-7)
    return torch.stack((first, torch.linalg.cross(last, first), last), -1)


def default_camera(height: int, width: int, device: torch.device) -> torch.Tensor:
    """`[3, 3]` upstream's guess for a photo without a camera: 60 degrees over the diagonal, centred."""
    f = math.hypot(width, height) / (2 * math.tan(math.radians(DEFAULT_FOV) / 2))
    return torch.tensor([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], dtype=torch.float32, device=device)


class Portable(Network, MeshRunner):
    """GMR and the GNM head model in plain PyTorch; float16: the network and the head model's offset tables."""

    dtypes = ("float32", "float16")
    Params = Params
    takes_intrinsics = True
    compiled_methods = ("_run",)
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
        """Build the network and the head model."""
        super().__init__(ctx)
        self._build()
        self.head = Head(ctx.weights()[1], ctx.torch_dtype).to(ctx.device)
        self.faces = self.head.faces.to(ctx.device)
        self.look = look(ctx.weights()[1]).to(ctx.device)
        self.landmarks = torch.tensor(
            [int(n.rpartition("-")[2]) for n in label_set(ctx.variant.output_info["label_set"])], device=ctx.device
        )

    def _network(self, crops: torch.Tensor, *extra: torch.Tensor) -> torch.Tensor:
        """Crops and camera features `[P, 48]` -> `[P, 24 + 3 + 253 + 383]` raw head outputs."""
        return torch.cat(self.decoder(self._tokens(crops), *extra), -1)

    def module(self) -> torch.nn.Module:
        """Face crops `[B, 3, 252, 252]` in 0..1 and camera features `[B, 48]` -> the raw head outputs `[B, 663]`."""
        parts = torch.nn.ModuleList(self.networks())
        return Forward(parts, lambda _net, x, camera: self._network(x, camera), output_names=("parameters",))

    def example_extras(self, crops: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """`module()`'s camera features: the default camera of an image of the crop's size."""
        side = self.ctx.params.size
        return (camera_features(default_camera(side, side, crops.device)[None], side).expand(crops.shape[0], -1),)

    @host
    def __call__(
        self, image: torch.Tensor, boxes: torch.Tensor | None, intrinsics: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        """Head meshes of the faces in `boxes`; every score is 1 (the network predicts no confidence)."""
        assert boxes is not None  # noqa: S101 - the task API checks top-down calls
        side = self.ctx.params.size
        camera = default_camera(*image.shape[-2:], image.device) if intrinsics is None else intrinsics
        centre, size = regions(boxes.float())
        zoom = side / size[:, 0]
        cameras = camera.float().expand(len(boxes), 3, 3).clone()
        cameras[:, :2, 2] -= centre - size / 2
        cameras[:, :2] *= zoom[:, None, None]
        crops = crop(image, centre, size, side, replicate=True)
        features = camera_features(cameras, side)
        out = [self._run(c, f) for c, f in zip(crops.split(8), features.split(8), strict=True)]
        raw = torch.cat(out).split((6 * JOINTS, 3, IDENTITY, EXPRESSION), -1)
        focal = cameras[:, [0, 1], [0, 1]]
        depth = focal[:, :1] * FOCAL_UNIT / F.softplus(raw[1][:, 2:]).clamp(min=1.1920929e-07)
        place = (raw[1][:, :2] + side / 2 - cameras[:, :2, 2]) / focal * depth
        translation = torch.cat((place, depth), 1)
        rotations = _rotations(raw[0])
        vertices, joints = self.head(raw[2], raw[3], rotations)
        points = vertices[:, self.landmarks]
        seen = (points + translation[:, None]) @ camera.float().T
        ones = seen.new_ones(points.shape[:2])
        return {
            "keypoints": seen[..., :2] / seen[..., 2:],
            "keypoint_scores": ones,
            "scores": ones[:, 0],
            "keypoints_3d": points,
            "translation": translation,
            "focal": camera[0, 0].float().expand(len(boxes)).clone(),
            "vertices": vertices,
            "shape_params": raw[2],
            "expression_params": raw[3],
            "joint_coords": joints,
            "local_rotations": rotations,
        }


class Kernels(Portable):
    """GMR in float16 with our attention and matrix-product kernels, replayed from a CUDA graph."""

    module = Runner.module  # the kernels are not exportable

    def __init__(self, ctx: Context) -> None:
        """The portable network, then the kernels."""
        super().__init__(ctx)
        self._accelerate()


RUNNERS = {"portable": Portable, "kernels": Kernels}
