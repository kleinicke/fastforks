"""GEM-X Body Pose: the SOMA parameter decoder on DINOv3 ViT-H+ features, with the camera decode.

Adapted from `NVlabs/GEM-X` at 4aef1452e5df171deff4f293c08e643eb450981e (Apache-2.0, NVIDIA CORPORATION &
AFFILIATES): `gem/pose/heads/soma_body_head.py`, `heads/transformer_decoder.py`, `conditioning/cliff.py`,
`common/geometry/rotations.py` (`rot6d_to_rotmat`) and `common/camera.py` (`compute_transl_full_cam`). Changed:
the release's single configuration only, one query token, `head_state` renames the checkpoint's parameters.

The backbone is `features.models.dinov3` (`vith16plus`); the head takes its patch tokens after the final norm.
Everything here is float32, as upstream's camera and geometry are.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, cast

import torch
import torch.nn.functional as F
from torch import nn

if TYPE_CHECKING:
    from collections.abc import Mapping

DIM = 1024  # fixed: decoder width
DEPTH = 6  # fixed: decoder layers
HEADS = 8  # fixed: attention heads
HEAD_DIM = 64  # fixed: per head
CONTEXT = 1280  # fixed: ViT-H+ channels
JOINTS = 77  # fixed: SOMA joints incl. the global orientation
POSE = JOINTS * 6  # fixed: 6D rotation per joint
IDENTITY = 128  # fixed: SOMA identity coefficients
SCALES = 56  # fixed: local scales the head predicts (the global one is 1)
CLIFF = 3  # fixed: box centre offset and size over fx
MIN_CAMERA_SCALE = 0.25  # fixed: upstream's clamp of the crop camera scale


class GemBody(NamedTuple):
    """The head's outputs for `B` crops."""

    rotations: torch.Tensor  # [B, 77, 3, 3]: global orientation, then the 76 body joints
    identity: torch.Tensor  # [B, 128]
    scales: torch.Tensor  # [B, 57]: the fixed global scale (1), then 56 local ones
    camera: torch.Tensor  # [B, 3]: crop camera [s, tx, ty]
    token: torch.Tensor  # [B, 1024]: the final query (the motion model's per-frame input)


class _Layer(nn.Module):
    """Pre-norm self-attention, cross-attention to the image and a GELU MLP, each residual."""

    def __init__(self) -> None:
        super().__init__()
        inner = HEADS * HEAD_DIM
        self.self_norm, self.cross_norm, self.mlp_norm = nn.LayerNorm(DIM), nn.LayerNorm(DIM), nn.LayerNorm(DIM)
        self.qkv = nn.Linear(DIM, 3 * inner, bias=False)
        self.self_out = nn.Linear(inner, DIM)
        self.kv = nn.Linear(CONTEXT, 2 * inner, bias=False)
        self.q = nn.Linear(DIM, inner, bias=False)
        self.cross_out = nn.Linear(inner, DIM)
        self.up, self.down = nn.Linear(DIM, DIM), nn.Linear(DIM, DIM)
        self.folded = False  # kernels mode: `_folded` for the one query

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        if self.folded:
            return self._folded(x, context)
        b = x.shape[0]
        qkv = self.qkv(self.self_norm(x)).view(b, -1, 3, HEADS, HEAD_DIM).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        x = x + self.self_out(y.transpose(1, 2).flatten(2))
        kv = self.kv(context).view(b, -1, 2, HEADS, HEAD_DIM).permute(2, 0, 3, 1, 4)
        q = self.q(self.cross_norm(x)).view(b, -1, HEADS, HEAD_DIM).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, kv[0], kv[1])
        x = x + self.cross_out(y.transpose(1, 2).flatten(2))
        return x + self.down(F.gelu(self.up(self.mlp_norm(x))))

    def _folded(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """`forward` for one query token `[B, 1, DIM]`, float32 up to summation order.

        Self-attention over one token is its value. In the cross-attention, the key projection is applied to the
        query (scores = context W_k^T q) and the value projection after the weighted sum (W_v (context^T p)), so the
        `[B, N, 2 * 512]` keys and values are never formed: ~60x fewer FLOPs for N = 256.
        """
        b, inner = x.shape[0], HEADS * HEAD_DIM
        x = x + self.self_out(F.linear(self.self_norm(x), self.qkv.weight[2 * inner :]))
        wk, wv = self.kv.weight.view(2, HEADS, HEAD_DIM, CONTEXT).unbind(0)
        q = self.q(self.cross_norm(x)).view(b, HEADS, HEAD_DIM) * HEAD_DIM**-0.5  # exact: a power of two
        p = torch.softmax(torch.einsum("bhd,hdc->bhc", q, wk) @ context.transpose(1, 2), -1)  # [B, 8, N]
        y = torch.einsum("bhc,hdc->bhd", p @ context, wv).reshape(b, 1, inner)
        x = x + self.cross_out(y)
        return x + self.down(F.gelu(self.up(self.mlp_norm(x))))


def _readout(outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(DIM, DIM), nn.GELU(), nn.Linear(DIM, outputs))


class BodyHead(nn.Module):
    """One query per crop: the mean body and the CLIFF box features make the token, six layers read the image."""

    def __init__(self) -> None:
        """Uninitialised network (load `head_state` of a checkpoint)."""
        super().__init__()
        self.init_pose = nn.Parameter(torch.empty(1, POSE))
        self.init_shape = nn.Parameter(torch.empty(1, IDENTITY + SCALES))
        self.init_cam = nn.Parameter(torch.empty(1, 3))
        self.init_to_token = nn.Linear(POSE + IDENTITY + SCALES + 3 + CLIFF, DIM)
        self.pos_embedding = nn.Parameter(torch.empty(1, 1, DIM))
        self.layers = nn.ModuleList(_Layer() for _ in range(DEPTH))
        self.decpose, self.decshape, self.deccam = _readout(POSE), _readout(IDENTITY + SCALES), _readout(3)

    def forward(self, context: torch.Tensor, cliff: torch.Tensor) -> GemBody:
        """Decode patch tokens `[B, h * w, 1280]` and CLIFF features `[B, 3]` (`cliff_features`)."""
        b = context.shape[0]
        init = [cast("torch.Tensor", p).expand(b, -1) for p in (self.init_pose, self.init_shape, self.init_cam)]
        x = self.init_to_token(torch.cat([*init, cliff], 1))[:, None] + self.pos_embedding
        for layer in self.layers:
            x = layer(x, context)
        token = x[:, 0]
        pose = self.decpose(token) + init[0]
        shape = self.decshape(token) + init[1]
        camera = self.deccam(token) + init[2]
        camera = torch.cat([camera[:, :1].clamp(min=MIN_CAMERA_SCALE), camera[:, 1:]], 1)
        scales = torch.cat([shape.new_ones(b, 1), shape[:, IDENTITY:]], 1)
        return GemBody(rotation_matrices(pose).view(b, JOINTS, 3, 3), shape[:, :IDENTITY], scales, camera, token)


def rotation_matrices(six: torch.Tensor) -> torch.Tensor:
    """Gram-Schmidt of 6D rotations `[..., 6 * n]` (the first column, then the second) -> `[m, 3, 3]`."""
    first, second = six.reshape(-1, 2, 3).unbind(1)
    first = F.normalize(first, dim=-1)
    second = F.normalize(second - (first * second).sum(-1, keepdim=True) * first, dim=-1)
    return torch.stack([first, second, torch.linalg.cross(first, second)], -1)


def cliff_features(boxes: torch.Tensor, intrinsics: torch.Tensor) -> torch.Tensor:
    """Square boxes `[B, 3]` (centre, size) and intrinsics `[B, 3, 3]` -> centre offset and size over fx."""
    return torch.cat([boxes[:, :2] - intrinsics[:, :2, 2], boxes[:, 2:]], 1) / intrinsics[:, :1, 0]


def translation(camera: torch.Tensor, boxes: torch.Tensor, intrinsics: torch.Tensor) -> torch.Tensor:
    """Crop camera `[B, 3]` -> translation of the body in the full image's camera, in metres."""
    sb = camera[:, 0] * boxes[:, 2] + 1e-9
    xy = camera[:, 1:] + 2 * (boxes[:, :2] - intrinsics[:, :2, 2]) / sb[:, None]
    return torch.cat([xy, (2 * intrinsics[:, 0, 0] / sb)[:, None]], 1)


_LAYER_NAMES = {  # upstream's names inside `transformer.transformer.layers.{i}`
    "0.norm": "self_norm",
    "0.fn.to_qkv": "qkv",
    "0.fn.to_out.0": "self_out",
    "1.norm": "cross_norm",
    "1.fn.to_kv": "kv",
    "1.fn.to_q": "q",
    "1.fn.to_out.0": "cross_out",
    "2.norm": "mlp_norm",
    "2.fn.net.0": "up",
    "2.fn.net.3": "down",
}


def head_state(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Rename upstream's head parameters (without their `soma_head.` / `task.head.` prefix) to `BodyHead`'s."""
    renamed = {}
    for key, value in state.items():
        name = key.removeprefix("transformer.")
        if name.startswith("transformer.layers."):
            _, _, index, rest = name.split(".", 3)
            module, leaf = rest.rsplit(".", 1)
            name = f"layers.{index}.{_LAYER_NAMES[module]}.{leaf}"
        renamed[name] = value
    return renamed
