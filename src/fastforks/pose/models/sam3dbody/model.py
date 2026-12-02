"""SAM 3D Body runner: body mesh recovery per person box (`pipeline.Estimator`).

The image backbone is DINOv3 ViT-H+ (`features.models.dinov3.net`) with the weights of this checkpoint; the mesh
comes from the MHR body model (`mhr`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from fastforks._core.checkpoint import load_strict
from fastforks.features.models.dinov3.native import backbone_periods, backbone_state
from fastforks.features.models.dinov3.net import CONFIGS, DINOv3ViT
from fastforks.pose._runner import MeshRunner
from fastforks.shared.arena import upload

from . import net
from .mhr import MHR
from .params import KEYPOINTS, mesh_shapes
from .pipeline import Estimator

if TYPE_CHECKING:
    from fastforks.pose._runner import Context

ARCH = "vith16plus"
_STREAM_SCALE = 8.0  # fixed: the fp16 residual stream of ViT-H+ runs past 65504 without it (as `features` DINOv3)
_BACKBONE = "backbone."


def _backbone(sd: dict[str, torch.Tensor], what: str, device: torch.device, dtype: torch.dtype) -> DINOv3ViT:
    with torch.device("meta"):
        vit = DINOv3ViT(CONFIGS[ARCH])
    scale = _STREAM_SCALE if dtype == torch.float16 else 1.0
    vit = vit.load(backbone_state(sd), scale, what, dtype).eval().pack()
    vit.periods = backbone_periods(sd)
    if device.type == "cuda":
        upload(vit, device)
        return vit
    return vit.to(device)


class Portable(MeshRunner):
    """Plain PyTorch. float16: the backbone's weights and activations; the decoders and the body model stay float32."""

    dtypes = ("float32", "float16")

    def __init__(self, ctx: Context) -> None:
        """Build the backbone, the decoders and the body model."""
        super().__init__(ctx)
        what = f"{ctx.variant.ref} checkpoint"
        sd = ctx.state_dict(0, strip="")
        with torch.device("meta"):
            heads = net.SAM3DBody()
        load_strict(heads, {k: v for k, v in sd.items() if not k.startswith(_BACKBONE)}, what, assign=True)
        heads.eval().to(ctx.device, torch.float32)
        backbone = _backbone(sd, what, ctx.device, ctx.torch_dtype)
        del sd
        mhr = MHR(ctx.state_dict(1, strip=""), ctx.device)
        self.nets = (heads, backbone)
        self.estimator = Estimator(heads, backbone, mhr, ctx.device, ctx.torch_dtype)
        self.faces = mhr.faces
        self.mesh_shapes = mesh_shapes(mhr.base_shape.shape[0], mhr.offsets.shape[0])

    def networks(self) -> tuple[torch.nn.Module, ...]:
        """The decoders and the backbone; the pipeline around them is data dependent, so there is no `module()`."""
        return self.nets

    def __call__(self, image: torch.Tensor, boxes: torch.Tensor | None) -> dict[str, torch.Tensor]:
        """Meshes and keypoints of the people in `boxes`; every score is 1 (the network predicts no confidence)."""
        assert boxes is not None  # noqa: S101 - the task API checks top-down calls
        out = self.estimator(image, boxes.float())
        people = boxes.shape[0]
        out["keypoint_scores"] = boxes.new_ones(people, KEYPOINTS, dtype=torch.float32)
        out["scores"] = boxes.new_ones(people, dtype=torch.float32)
        return out


RUNNERS = {"portable": Portable}
