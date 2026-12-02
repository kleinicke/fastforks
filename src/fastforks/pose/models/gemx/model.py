"""GEM-X Body Pose: DINOv3 ViT-H+ (`features.models.dinov3`), `net.BodyHead` and the SOMA body model (`soma`).

`BodyPose` is the network stage (SOMA parameters and the crop camera); `Portable` and `Kernels` add the body model and
return the meshes. `Kernels` runs the backbone with DINOv3's fastbb and fused fp16-accumulate GEMM kernels.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np
import torch

from fastforks._core import runner as core
from fastforks._core.checkpoint import load_strict
from fastforks.features.models.dinov3 import model as dino
from fastforks.features.models.dinov3.config import REGISTERS
from fastforks.features.models.dinov3.native import backbone_periods, backbone_state
from fastforks.features.models.dinov3.net import CONFIGS, DINOv3ViT
from fastforks.features.models.dinov3.params import Params as DinoParams
from fastforks.pose._runner import MeshRunner

from . import cuda, host, net, soma_correctives, soma_rig
from .params import mesh_shapes
from .soma import Body

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from fastforks.pose._runner import Context

ARCH = "vith16plus"
_STREAM_SCALE = 8.0  # fixed: the fp16 residual stream of ViT-H+ runs past 65504 without it (as `features` DINOv3)
_HEAD = "soma_head."


def _head(sd: Mapping[str, torch.Tensor], what: str, device: torch.device) -> net.BodyHead:
    with torch.device("meta"):
        head = net.BodyHead()
    state = {k.removeprefix(_HEAD): v for k, v in sd.items() if k.startswith(_HEAD)}
    load_strict(head, net.head_state(state), what, assign=True)
    return head.eval().to(device, torch.float32)


def _plain_backbone(
    sd: Mapping[str, torch.Tensor], what: str, device: torch.device, dtype: torch.dtype
) -> Callable[[torch.Tensor], torch.Tensor]:
    with torch.device("meta"):
        vit = DINOv3ViT(CONFIGS[ARCH])
    scale = _STREAM_SCALE if dtype == torch.float16 else 1.0
    vit.load(backbone_state(sd), scale, what, dtype).eval().pack()
    vit.periods = backbone_periods(sd)
    return vit.to(device)


class BodyPose:
    """The two networks of `body_s240000.ckpt`: `backbone` (crops `[B, 3, 256, 256]` -> tokens) and the head."""

    def __init__(
        self, backbone: Callable[[torch.Tensor], torch.Tensor], head: net.BodyHead, dtype: torch.dtype
    ) -> None:
        """`backbone` takes crops of `dtype` and returns `[B, 1 + REGISTERS + 256, C]`; the head stays float32."""
        self.backbone, self.head, self.dtype = backbone, head, dtype
        self.device = next(head.parameters()).device

    def network(self, crops: torch.Tensor, cliff: torch.Tensor) -> net.GemBody:
        """Normalised crops `[B, 3, 256, 256]` and CLIFF features `[B, 3]` -> the head's outputs."""
        return self.head(self.backbone(crops)[:, 1 + REGISTERS :].float(), cliff)


class Portable(MeshRunner):
    """Plain PyTorch. float16: the backbone; the head and the body model stay float32."""

    dtypes = ("float32", "float16")
    compiled_methods = ("network",)  # the rest of a call is host code: NumPy crops and the SOMA fit

    def __init__(self, ctx: Context) -> None:
        """Build the backbone, the head and the SOMA body model."""
        super().__init__(ctx)
        what = f"{ctx.variant.ref} checkpoint"
        sd = ctx.state_dict(0, key="state_dict", strip="")
        self.pose = self._pose(ctx, sd, what)
        del sd
        rig = soma_rig.load(*ctx.weights()[2:5])
        corrective = soma_correctives.arrays(ctx.state_dict(1, strip=""))
        self.body = Body(rig, corrective, ctx.device)
        self.faces = torch.from_numpy(np.asarray(rig.faces, np.int64)).to(ctx.device)
        self.mesh_shapes = mesh_shapes(len(rig.mean))

    def _pose(self, ctx: Context, sd: Mapping[str, torch.Tensor], what: str) -> BodyPose:
        head = _head(sd, what, ctx.device)
        return BodyPose(_plain_backbone(sd, what, ctx.device, ctx.torch_dtype), head, ctx.torch_dtype)

    def networks(self) -> tuple[torch.nn.Module, ...]:
        """The backbone (if a module) and the head; the pipeline around them is data dependent: no `module()`."""
        return tuple(m for m in (self.pose.backbone, self.pose.head) if isinstance(m, torch.nn.Module))

    @torch.no_grad()
    def network(self, crops: torch.Tensor, cliff: torch.Tensor) -> net.GemBody:
        """The two networks on the crops: SOMA parameters and the crop camera."""
        return self.pose.network(crops, cliff)

    @core.host
    @torch.no_grad()
    def __call__(self, image: torch.Tensor, boxes: torch.Tensor | None) -> dict[str, torch.Tensor]:
        """Meshes and keypoints of the people in `boxes`; every score is 1 (the network predicts no confidence)."""
        assert boxes is not None  # noqa: S101 - the task API checks top-down calls
        height, width = image.shape[-2:]
        picture = (image[0].permute(1, 2, 0) * 255).round().clamp(0, 255).byte()
        squares = host.square_boxes(boxes.float().cpu().numpy())
        k = host.default_intrinsics(width, height, len(squares))
        if self.pose.device.type == "cuda":  # the same integer arithmetic on the device
            crops = cuda.prepare(picture, squares, self.pose.device).to(self.pose.dtype)
        else:
            crops = torch.from_numpy(host.prepare(picture.cpu().numpy(), squares)).to(self.pose.device, self.pose.dtype)
        cliff = torch.from_numpy(host.cliff_features(squares, k)).to(self.pose.device)
        body = self.network(crops, cliff)
        shift = host.translation(body.camera.cpu().numpy(), squares, k)
        zero = np.zeros_like(shift)  # the vertices and joints around the body origin; `translation` is returned apart
        out = self.body(body.identity.cpu().numpy(), body.scales.cpu().numpy(), body.rotations.cpu().numpy(), zero)
        device = image.device
        t = torch.from_numpy(shift).to(device)
        joints = out["joints"]
        cam = joints + t[:, None]
        focal = torch.from_numpy(k[:, 0, 0]).to(device)
        centre = torch.from_numpy(k[:, :2, 2]).to(device)
        keypoints = focal[:, None, None] * cam[..., :2] / cam[..., 2:] + centre[:, None]
        people = len(squares)
        return {
            "keypoints": keypoints,
            "keypoint_scores": torch.ones(people, joints.shape[1], device=device),
            "scores": torch.ones(people, device=device),
            "keypoints_3d": joints,
            "vertices": out["vertices"],
            "translation": t,
            "focal": focal,
            "shape_params": body.identity.to(device),
            "scale_params": body.scales.to(device),
            "joint_coords": joints,
            "joint_rotations": body.rotations.to(device),
        }


class Kernels(Portable):
    """The backbone on DINOv3's `Kernels` (fastbb flash attention, fused fp16-accumulate GEMMs, RoPE, CUDA graphs)."""

    def _pose(self, ctx: Context, sd: Mapping[str, torch.Tensor], what: str) -> BodyPose:
        params = DinoParams(arch=ARCH, fp16_accumulate=False)
        dctx = dataclasses.replace(ctx, params=params, user_state=backbone_state(sd))
        runner = dino.Kernels(dctx)
        runner.net.periods = backbone_periods(sd)
        self.runner = runner
        return BodyPose(lambda x: runner(x, ())["last_hidden_state"], _head(sd, what, ctx.device), torch.float32)


RUNNERS = {"portable": Portable, "kernels": Kernels}
