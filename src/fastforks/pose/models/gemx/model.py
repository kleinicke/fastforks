"""GEM-X Body Pose in plain PyTorch: body mesh recovery per person box.

DINOv3 ViT-H+ (`features.models.dinov3`) and `net.BodyHead` on the person crops give SOMA parameters and a crop
camera; the SOMA body model (`soma`) poses the 77 joints and the mesh.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from fastforks._core.checkpoint import load_strict
from fastforks.features.models.dinov3.config import REGISTERS
from fastforks.features.models.dinov3.native import backbone_periods, backbone_state
from fastforks.features.models.dinov3.net import CONFIGS, DINOv3ViT
from fastforks.pose._runner import MeshRunner
from fastforks.shared.arena import upload

from . import host, net, soma, soma_correctives, soma_rig

if TYPE_CHECKING:
    from collections.abc import Mapping

    from fastforks.pose._runner import Context

ARCH = "vith16plus"
_STREAM_SCALE = 8.0  # fixed: the fp16 residual stream of ViT-H+ runs past 65504 without it (as `features` DINOv3)
_HEAD = "soma_head."


class BodyPose:
    """The two networks of `body_s240000.ckpt`. float16: the backbone; the head stays float32."""

    def __init__(self, sd: Mapping[str, torch.Tensor], what: str, device: torch.device, dtype: torch.dtype) -> None:
        """`sd`: the checkpoint's `state_dict` entry with its key names."""
        with torch.device("meta"):
            backbone, head = DINOv3ViT(CONFIGS[ARCH]), net.BodyHead()
        scale = _STREAM_SCALE if dtype == torch.float16 else 1.0
        backbone.load(backbone_state(sd), scale, what, dtype).eval().pack()
        backbone.periods = backbone_periods(sd)
        state = {k.removeprefix(_HEAD): v for k, v in sd.items() if k.startswith(_HEAD)}
        load_strict(head, net.head_state(state), what, assign=True)
        if device.type == "cuda":
            upload(backbone, device)
            self.backbone = backbone
        else:
            self.backbone = backbone.to(device)
        self.head = head.eval().to(device, torch.float32)
        self.device, self.dtype = device, dtype

    @torch.inference_mode()
    def __call__(self, image: np.ndarray, squares: np.ndarray, intrinsics: np.ndarray) -> net.GemBody:
        """The people in `squares` `[B, 3]` (`host.square_boxes`) of a uint8 RGB image, one forward."""
        crops = torch.from_numpy(host.prepare(image, squares)).to(self.device, self.dtype)
        context = self.backbone(crops)[:, 1 + REGISTERS :].float()
        cliff = torch.from_numpy(host.cliff_features(squares, intrinsics)).to(self.device)
        return self.head(context, cliff)


class Portable(MeshRunner):
    """Plain PyTorch. float16: the backbone's weights and activations; the head and the body model stay float32."""

    dtypes = ("float32", "float16")

    def __init__(self, ctx: Context) -> None:
        """Build the two networks and the body model."""
        super().__init__(ctx)
        sd = ctx.state_dict(0, key="state_dict", strip="")
        self.pose = BodyPose(sd, f"{ctx.variant.ref} checkpoint", ctx.device, ctx.torch_dtype)
        del sd
        rig = soma_rig.load(*ctx.weights()[2:5])
        self.body = soma.Body(rig, soma_correctives.arrays(ctx.state_dict(1, strip="")), ctx.device)
        self.faces = torch.from_numpy(rig.faces.astype(np.int64)).to(ctx.device)
        self.mesh_shapes = host.mesh_shapes(len(rig.shape))

    def networks(self) -> tuple[torch.nn.Module, ...]:
        """The head and the backbone; the body model around them runs partly in NumPy, so there is no `module()`."""
        return (self.pose.head, self.pose.backbone)

    def __call__(self, image: torch.Tensor, boxes: torch.Tensor | None) -> dict[str, torch.Tensor]:
        """Meshes and keypoints of the people in `boxes`; every score is 1 (the network predicts no confidence)."""
        assert boxes is not None  # noqa: S101 - the task API checks top-down calls
        pixels = host.frame(image.float().cpu().numpy())
        squares = host.square_boxes(boxes.float().cpu().numpy())

        def put(a: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(self.ctx.device)

        parts: list[dict[str, torch.Tensor]] = []
        for s in range(0, len(squares), host.CHUNK):
            chunk = squares[s : s + host.CHUNK]
            k = host.default_intrinsics(pixels.shape[1], pixels.shape[0], len(chunk))
            got = {name: t.cpu().numpy() for name, t in self.pose(pixels, chunk, k)._asdict().items()}
            body = self.body(got["identity"], got["scales"], got["rotations"], np.zeros((len(chunk), 3), np.float32))
            seen = host.people(body["joints"].cpu().numpy(), host.translation(got["camera"], chunk, k), k)
            out = {name: put(a) for name, a in seen.items()}
            out["keypoints_3d"], out["vertices"] = body["joints"], body["vertices"]
            out["local_rotations"] = put(got["rotations"])
            out["shape_params"], out["scale_params"] = put(got["identity"]), put(got["scales"])
            parts.append(out)
        return {name: torch.cat([p[name] for p in parts]) for name in parts[0]}


RUNNERS = {"portable": Portable}
