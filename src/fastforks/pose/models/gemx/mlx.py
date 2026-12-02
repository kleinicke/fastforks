"""GEM-X Body Pose on Apple MLX: the DINOv3 ViT-H+ of `features.models.dinov3.mlx_net` and `mlx_net`'s head.

No registered runner yet (see `model`). `arrays` converts a loaded checkpoint (needs torch); `BodyPose` does not.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.mlx import mx
from fastforks.features.models.dinov3 import mlx_net as dinov3
from fastforks.features.models.dinov3.config import CONFIGS, PATCH, REGISTERS, rope_table_host
from fastforks.shared.mlx_vit import rope_tables

from . import host, mlx_net

if TYPE_CHECKING:
    from collections.abc import Mapping

    import torch

ARCH = "vith16plus"
STREAM_SCALE = 8.0  # fixed: the fp16 residual stream of ViT-H+ runs past 65504 without it (as `features` DINOv3)
VIT = "vit."  # the backbone's arrays (run dtype); everything else is stored float32
PERIODS = "rope_periods"  # the checkpoint's RoPE periods (float32)
_HEAD = "soma_head."


def arrays(sd: Mapping[str, torch.Tensor], dtype: str) -> dict[str, mx.array]:
    """The checkpoint's `state_dict` entry -> the backbone (`vit.`, `dtype`) and the head and periods (float32)."""
    from fastforks.features.models.dinov3.native import backbone_periods, backbone_state  # noqa: PLC0415 - torch

    from . import net  # noqa: PLC0415 - converting imports torch

    scale = STREAM_SCALE if dtype == "float16" else 1.0
    vit = dinov3.divide_stream(dinov3.prepare(backbone_state(sd)), scale)
    out = {VIT + k: v.astype(getattr(mx, dtype)) for k, v in vit.items()}
    out[PERIODS] = mx.array(backbone_periods(sd).numpy())
    head = {k.removeprefix(_HEAD): v for k, v in sd.items() if k.startswith(_HEAD)}
    out.update(mlx_net.prepare({k: v.float().numpy() for k, v in net.head_state(head).items()}))
    return out


class BodyPose:
    """`model.BodyPose` on MLX arrays."""

    def __init__(self, converted: Mapping[str, mx.array], dtype: str) -> None:
        """`converted`: `arrays` for the same `dtype`."""
        self.cfg = CONFIGS[ARCH]
        self.vit = {k[len(VIT) :]: v for k, v in converted.items() if k.startswith(VIT)}
        self.head = {k: v for k, v in converted.items() if not k.startswith(VIT) and k != PERIODS}
        self.scale = STREAM_SCALE if dtype == "float16" else 1.0
        self.dtype = getattr(mx, dtype)
        cells = host.SIZE // PATCH
        head_dim = self.cfg.hidden_size // self.cfg.num_heads
        cos, sin = rope_table_host(cells, cells, head_dim, self.cfg.rope_theta, np.array(converted[PERIODS]))
        self.rope = tuple(a.astype(self.dtype) for a in rope_tables(mx.array(cos), mx.array(sin), 1 + REGISTERS))

    def __call__(self, image: np.ndarray, squares: np.ndarray, intrinsics: np.ndarray) -> dict[str, mx.array]:
        """`net.GemBody`'s fields for the people in `squares` of a uint8 RGB image, one forward."""
        crops = mx.array(host.prepare(image, squares)).astype(self.dtype)
        tokens = dinov3.forward(self.vit, self.cfg, (), self.scale, crops, *self.rope)[0]
        context = tokens[:, 1 + REGISTERS :].astype(mx.float32)
        mx.eval(context)
        out = mlx_net.forward(self.head, context, mx.array(host.cliff_features(squares, intrinsics)))
        mx.eval(out)
        return out
