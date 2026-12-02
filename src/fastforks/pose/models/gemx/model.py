"""GEM-X Body Pose in plain PyTorch: DINOv3 ViT-H+ (`features.models.dinov3`) and `net.BodyHead` on person crops.

No registered runner yet: this stage ends at SOMA parameters and the crop camera; keypoints and meshes need the SOMA
body model.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from fastforks._core.checkpoint import load_strict
from fastforks.features.models.dinov3.config import REGISTERS
from fastforks.features.models.dinov3.native import backbone_periods, backbone_state
from fastforks.features.models.dinov3.net import CONFIGS, DINOv3ViT

from . import host, net

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np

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
