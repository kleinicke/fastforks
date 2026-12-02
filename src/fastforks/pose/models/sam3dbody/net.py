"""SAM 3D Body's prompt encoder, body / hand decoders and heads, with the parameter names of Meta's `model.ckpt`.

The backbone is the family's DINOv3 ViT-H+ (`features.models.dinov3`); `backbone_state` renames Meta's DINOv3
parameters to that network's. Everything here runs in float32, as Meta's code does whatever the backbone's precision.

One network per branch: the body decoder works on the person crop, the hand decoder on hand crops; the modules of the
hand branch carry the suffix `_hand`. Both share the prompt encoder, `prompt_to_token` and the hand detection heads.

A decoder pass (`SAM3DBody.decode`) over tokens `[pose, previous estimate, prompt, 2 hand boxes, 70 keypoints 2D,
70 keypoints 3D]`: after every layer the pose token is read out (`predict`: body model and camera), and the keypoint
tokens are updated with the predicted positions and the image features sampled there.
"""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F
from torch import nn

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

DIM = 1024  # fixed: SAM 3D Body decoder width
CONTEXT = 1280  # fixed: DINOv3 ViT-H+ feature width
DEPTH = 6  # fixed: decoder layers
HEADS = 8  # fixed: decoder attention heads
HEAD_DIM = 64  # fixed: decoder attention head width
VIT_DEPTH = 32  # fixed: DINOv3 ViT-H+ blocks
KEYPOINTS = 70  # fixed: MHR70 keypoint set
POSE = 519  # fixed: pose parameters (6 global rotation, 260 body, 45 shape, 28 scale, 108 hand, 72 face)
CAMERA = 3  # fixed: weak-perspective camera (scale, x, y)
CONDITION = 3  # fixed: CLIFF condition (centre x, centre y, size of the box, over the focal length)
GRID = 32  # fixed: feature grid of the 512 px crop
RAY_BANDS = 16  # fixed: Fourier bands of the ray encoding
RAY_MAX_FREQUENCY = 32.0  # fixed: highest ray frequency (reference max_resolution / 2)
PELVIS = (9, 10)  # fixed: MHR70 hips
NOT_A_POINT, INVALID = -1, -2  # fixed: prompt labels (reference)
BEHIND = 1e-5  # fixed: smallest depth of a keypoint in front of the camera (reference)
CROP_EDGE = 0.5  # fixed: crop coordinates run from -0.5 to 0.5
_POSE_TOKEN, _PREVIOUS, _PROMPTS = 0, 1, 2  # fixed: token slots


class LayerNorm2d(nn.Module):
    """LayerNorm over the channels of `[B, C, H, W]`."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        """Weight and bias per channel."""
        super().__init__()
        self.weight = nn.Parameter(torch.empty(channels))
        self.bias = nn.Parameter(torch.empty(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalise each position over its channels."""
        x = F.layer_norm(x.permute(0, 2, 3, 1), self.weight.shape, self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2)


class FFN(nn.Module):
    """`Linear, activation, Linear` under Meta's names (`layers.0.0`, `layers.1`)."""

    def __init__(self, inputs: int, hidden: int, outputs: int, activation: type[nn.Module] = nn.ReLU) -> None:
        """Two linear layers around `activation`."""
        super().__init__()
        self.layers = nn.Sequential(nn.Sequential(nn.Linear(inputs, hidden), activation()), nn.Linear(hidden, outputs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply both layers."""
        return self.layers(x)


class MLP(nn.Module):
    """Linear layers with ReLU between them (`layers.<i>`)."""

    def __init__(self, inputs: int, hidden: int, outputs: int, depth: int) -> None:
        """`depth` linear layers."""
        super().__init__()
        widths = [inputs] + [hidden] * (depth - 1) + [outputs]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in itertools.pairwise(widths))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the layers."""
        for i, layer in enumerate(self.layers):
            x = layer(F.relu(x) if i else x)
        return x


class PositionEmbedding(nn.Module):
    """SAM's random Fourier embedding of points in `[0, 1]^2`."""

    positional_encoding_gaussian_matrix: torch.Tensor

    def __init__(self, features: int) -> None:
        """The frequency matrix (from the checkpoint)."""
        super().__init__()
        self.register_buffer("positional_encoding_gaussian_matrix", torch.empty(2, features))

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        """`[..., 2]` points -> `[..., 2 * features]`."""
        angles = 2 * math.pi * ((2 * points - 1) @ self.positional_encoding_gaussian_matrix)
        return torch.cat((angles.sin(), angles.cos()), -1)

    def grid(self, size: int) -> torch.Tensor:
        """`[1, 2 * features, size, size]` embedding of the cell centres."""
        c = (torch.arange(size, device=self.positional_encoding_gaussian_matrix.device) + 0.5) / size
        y, x = torch.meshgrid(c, c, indexing="ij")
        return self.forward(torch.stack((x, y), -1)).permute(2, 0, 1)[None]


class PromptEncoder(nn.Module):
    """Keypoint prompts `[B, P, 3]` (x, y in `[0, 1]`, label) and the person mask."""

    def __init__(self) -> None:
        """Per-keypoint embeddings and the mask convolutions."""
        super().__init__()
        self.pe_layer = PositionEmbedding(CONTEXT // 2)
        self.point_embeddings = nn.ModuleList(nn.Embedding(1, CONTEXT) for _ in range(KEYPOINTS))
        self.not_a_point_embed = nn.Embedding(1, CONTEXT)
        self.invalid_point_embed = nn.Embedding(1, CONTEXT)
        layers: list[nn.Module] = []
        widths = (1, 4, 16, 64, 256)
        for a, b in itertools.pairwise(widths):
            layers += [nn.Conv2d(a, b, 2, 2), LayerNorm2d(b), nn.GELU()]
        self.mask_downscaling = nn.Sequential(*layers, nn.Conv2d(widths[-1], CONTEXT, 1))
        self.no_mask_embed = nn.Embedding(1, CONTEXT)

    def forward(self, keypoints: torch.Tensor) -> torch.Tensor:
        """Prompt embeddings `[B, P, C]`."""
        label = keypoints[..., 2:].long()
        table = torch.cat(
            [self.invalid_point_embed.weight, self.not_a_point_embed.weight]
            + [cast("nn.Embedding", e).weight for e in self.point_embeddings]
        )
        position = self.pe_layer(keypoints[..., :2])
        position = torch.where(label >= 0, position, 0.0)
        return position + table[label[..., 0] - INVALID]

    def mask(self, mask: torch.Tensor | None, batch: int) -> torch.Tensor:
        """What the mask adds to the image features: `[B, C, 32, 32]` of a `[B, 1, 512, 512]` mask, or its absence."""
        if mask is None:
            return self.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(batch, -1, GRID, GRID)
        return self.mask_downscaling(mask)


class CameraEncoder(nn.Module):
    """The image features conditioned on the viewing rays of the crop."""

    def __init__(self) -> None:
        """A 1x1 convolution over features and Fourier features of the rays."""
        super().__init__()
        self.conv = nn.Conv2d(CONTEXT + 3 * (2 * RAY_BANDS + 1), CONTEXT, 1, bias=False)
        self.norm = LayerNorm2d(CONTEXT)

    def forward(self, embeddings: torch.Tensor, rays: torch.Tensor) -> torch.Tensor:
        """`[B, C, h, w]` features and `[B, 2, h, w]` rays (x / z, y / z at the cell centres)."""
        position = torch.cat((rays, torch.ones_like(rays[:, :1])), 1).permute(0, 2, 3, 1)
        bands = torch.linspace(1.0, RAY_MAX_FREQUENCY, RAY_BANDS, device=rays.device)
        angles = math.pi * (position[..., None] * bands).flatten(-2)
        fourier = torch.cat((position, angles.sin(), angles.cos()), -1).permute(0, 3, 1, 2)
        return self.norm(self.conv(torch.cat((embeddings, fourier), 1)))


class Attention(nn.Module):
    """Multi-head attention of `query` to `key` / `value`."""

    def __init__(self, context: int) -> None:
        """Projections from the token width (queries) and `context` (keys, values)."""
        super().__init__()
        inner = HEADS * HEAD_DIM
        self.q_proj = nn.Linear(DIM, inner)
        self.k_proj = nn.Linear(context, inner)
        self.v_proj = nn.Linear(context, inner)
        self.proj = nn.Linear(inner, DIM)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        """`[B, N, DIM]`."""
        b, n, _ = query.shape

        def split(x: torch.Tensor) -> torch.Tensor:
            return x.reshape(x.shape[0], x.shape[1], HEADS, HEAD_DIM).transpose(1, 2)

        out = F.scaled_dot_product_attention(
            split(self.q_proj(query)), split(self.k_proj(key)), split(self.v_proj(value))
        )
        return self.proj(out.transpose(1, 2).reshape(b, n, -1))


class DecoderLayer(nn.Module):
    """Self-attention, cross-attention to the image, feed-forward; positions are added to queries and keys."""

    def __init__(self, *, first: bool) -> None:
        """The first layer's self-attention takes no positions."""
        super().__init__()
        self.first = first
        self.ln_pe_1 = nn.LayerNorm(DIM, eps=1e-6)
        self.ln_pe_2 = nn.LayerNorm(CONTEXT, eps=1e-6)
        self.ln1 = nn.LayerNorm(DIM, eps=1e-6)
        self.self_attn = Attention(DIM)
        self.ln2_1 = nn.LayerNorm(DIM, eps=1e-6)
        self.ln2_2 = nn.LayerNorm(CONTEXT, eps=1e-6)
        self.cross_attn = Attention(CONTEXT)
        self.ln3 = nn.LayerNorm(DIM, eps=1e-6)
        self.ffn = FFN(DIM, DIM, DIM, nn.GELU)

    def forward(
        self, x: torch.Tensor, image: torch.Tensor, x_position: torch.Tensor, image_position: torch.Tensor
    ) -> torch.Tensor:
        """Tokens `[B, N, DIM]` after this layer; `image` `[B, h * w, CONTEXT]`."""
        position = self.ln_pe_1(x_position)
        h = self.ln1(x)
        q = h if self.first else h + position
        x = x + self.self_attn(q, q, h)
        image = self.ln2_2(image)
        x = x + self.cross_attn(self.ln2_1(x) + position, image + self.ln_pe_2(image_position), image)
        return x + self.ffn(self.ln3(x))


class Decoder(nn.Module):
    """The decoder's layers and final norm (`SAM3DBody.decode` runs them)."""

    def __init__(self) -> None:
        """Six layers."""
        super().__init__()
        self.layers = nn.ModuleList(DecoderLayer(first=i == 0) for i in range(DEPTH))
        self.norm_final = nn.LayerNorm(DIM, eps=1e-6)


class PoseHead(nn.Module):
    """The pose head: its projection and the checkpoint's body-model tables (`body.Rig` applies them)."""

    joint_rotation: torch.Tensor
    scale_mean: torch.Tensor
    scale_comps: torch.Tensor
    hand_pose_mean: torch.Tensor
    hand_pose_comps: torch.Tensor
    keypoint_mapping: torch.Tensor
    right_wrist_coords: torch.Tensor
    root_coords: torch.Tensor
    local_to_world_wrist: torch.Tensor
    faces: torch.Tensor
    hand_joint_idxs_left: torch.Tensor
    hand_joint_idxs_right: torch.Tensor
    nonhand_param_idxs: torch.Tensor

    def __init__(self) -> None:
        """Projection and uninitialised tables."""
        super().__init__()
        self.proj = FFN(DIM, DIM, POSE)
        for name, shape in (
            ("joint_rotation", (127, 3, 3)),
            ("scale_mean", (68,)),
            ("scale_comps", (28, 68)),
            ("hand_pose_mean", (54,)),
            ("hand_pose_comps", (54, 54)),
            ("keypoint_mapping", (308, 18439 + 127)),
            ("right_wrist_coords", (3,)),
            ("root_coords", (3,)),
            ("local_to_world_wrist", (3, 3)),
        ):
            self.register_buffer(name, torch.empty(shape))
        for name, shape in (
            ("faces", (36874, 3)),
            ("hand_joint_idxs_left", (27,)),
            ("hand_joint_idxs_right", (27,)),
            ("nonhand_param_idxs", (145,)),
        ):
            self.register_buffer(name, torch.empty(shape, dtype=torch.int64))


class CameraHead(nn.Module):
    """The camera head's projection."""

    proj: FFN

    def __init__(self) -> None:
        """Pose token -> weak-perspective camera."""
        super().__init__()
        self.proj = FFN(DIM, DIM, CAMERA)


class SAM3DBody(nn.Module):
    """Everything of the checkpoint behind the backbone."""

    def __init__(self) -> None:
        """Uninitialised network (load strictly from `model.ckpt` without the `backbone.` keys)."""
        super().__init__()
        self.prompt_encoder = PromptEncoder()
        self.prompt_to_token = nn.Linear(CONTEXT, DIM)
        self.hand_pe_layer = PositionEmbedding(CONTEXT // 2)
        self.hand_box_embedding = nn.Embedding(2, DIM)
        self.hand_cls_embed = nn.Linear(DIM, 2)
        self.bbox_embed = MLP(DIM, DIM, 4, 3)
        for s in ("", "_hand"):
            for name, module in (
                ("head_pose", PoseHead()),
                ("init_pose", nn.Embedding(1, POSE)),
                ("head_camera", CameraHead()),
                ("init_camera", nn.Embedding(1, CAMERA)),
                ("init_to_token_mhr", nn.Linear(CONDITION + POSE + CAMERA, DIM)),
                ("prev_to_token_mhr", nn.Linear(POSE + CAMERA, DIM)),
                ("decoder", Decoder()),
                ("ray_cond_emb", CameraEncoder()),
                ("keypoint_embedding", nn.Embedding(KEYPOINTS, DIM)),
                ("keypoint_posemb_linear", FFN(2, DIM, DIM)),
                ("keypoint_feat_linear", nn.Linear(CONTEXT, DIM)),
                ("keypoint3d_embedding", nn.Embedding(KEYPOINTS, DIM)),
                ("keypoint3d_posemb_linear", FFN(3, DIM, DIM)),
            ):
                self.add_module(name + s, module)

    def branch(self, name: str, *, hand: bool) -> nn.Module:
        """The body's or the hand's module `name`."""
        return self.get_submodule(name + "_hand" if hand else name)

    def pose_head(self, *, hand: bool) -> PoseHead:
        """The body's or the hand's pose head."""
        return cast("PoseHead", self.branch("head_pose", hand=hand))

    def camera_head(self, *, hand: bool) -> CameraHead:
        """The body's or the hand's camera head."""
        return cast("CameraHead", self.branch("head_camera", hand=hand))

    def table(self, name: str, *, hand: bool) -> torch.Tensor:
        """The weight of the body's or the hand's embedding `name`."""
        return cast("nn.Embedding", self.branch(name, hand=hand)).weight

    def decode(  # noqa: PLR0913, PLR0917 - one decoder pass: its inputs
        self,
        embeddings: torch.Tensor,
        rays: torch.Tensor,
        condition: torch.Tensor,
        keypoints: torch.Tensor,
        predict: Callable[[torch.Tensor], dict[str, torch.Tensor]],
        previous: torch.Tensor | None = None,
        *,
        hand: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """(hand box tokens `[B, 2, DIM]`, the last read-out) of one decoder pass.

        Args:
            embeddings: Backbone features plus mask embedding `[B, CONTEXT, 32, 32]`.
            rays: `[B, 2, 32, 32]`.
            condition: `[B, 3]`.
            keypoints: Prompts `[B, P, 3]`.
            predict: Pose token `[B, DIM]` -> read-out with `keypoints_crop` `[B, 70, 2]` (-0.5 .. 0.5),
                `depth` `[B, 70]` and `keypoints_3d` `[B, 70, 3]` (and whatever else the caller wants back).
            previous: The estimate a prompt corrects `[B, POSE + CAMERA]`; default: the initial one.
            hand: Use the hand branch.
        """
        b = embeddings.shape[0]

        def get(name: str) -> nn.Module:
            return self.branch(name, hand=hand)

        initial = torch.cat((self.table("init_pose", hand=hand), self.table("init_camera", hand=hand)), -1).expand(
            b, -1
        )
        token = get("init_to_token_mhr")(torch.cat((condition, initial), -1))[:, None]
        prior = get("prev_to_token_mhr")(initial if previous is None else previous)[:, None]
        prompts = self.prompt_to_token(self.prompt_encoder(keypoints))
        pe = self.hand_pe_layer if hand else self.prompt_encoder.pe_layer
        image_position = pe.grid(GRID).flatten(2).transpose(1, 2)
        features = get("ray_cond_emb")(embeddings, rays)
        image = features.flatten(2).transpose(1, 2)
        k = KEYPOINTS
        tokens = torch.cat(
            (
                token,
                prior,
                prompts,
                self.hand_box_embedding.weight.expand(b, -1, -1),
                self.table("keypoint_embedding", hand=hand).expand(b, -1, -1),
                self.table("keypoint3d_embedding", hand=hand).expand(b, -1, -1),
            ),
            1,
        )
        boxes = _PROMPTS + prompts.shape[1]
        at_2d = slice(boxes + 2, boxes + 2 + k)
        at_3d = slice(boxes + 2 + k, boxes + 2 + 2 * k)
        position = torch.zeros_like(tokens)
        position[:, _PREVIOUS:boxes] = torch.cat((prior, prompts), 1)
        decoder = cast("Decoder", get("decoder"))
        for i, layer in enumerate(decoder.layers):
            tokens = layer(tokens, image, position, image_position)
            if i == len(decoder.layers) - 1:
                break
            read = predict(decoder.norm_final(tokens)[:, _POSE_TOKEN])
            crop = read["keypoints_crop"]
            valid = (crop.abs() <= CROP_EDGE).all(-1) & (read["depth"] >= BEHIND)
            valid = valid[..., None]
            sampled = F.grid_sample(features, (crop * 2)[:, :, None], align_corners=False)[..., 0].transpose(1, 2)
            points = read["keypoints_3d"]
            points = points - points[:, list(PELVIS)].mean(1, keepdim=True)
            tokens, position = tokens.clone(), position.clone()
            tokens[:, at_2d] += get("keypoint_feat_linear")(sampled * valid)
            position[:, at_2d] = get("keypoint_posemb_linear")(crop) * valid
            position[:, at_3d] = get("keypoint3d_posemb_linear")(points)
        tokens = decoder.norm_final(tokens)
        return tokens[:, boxes : boxes + 2], predict(tokens[:, _POSE_TOKEN])


def backbone_state(sd: Mapping[str, torch.Tensor], prefix: str = "backbone.encoder.") -> dict[str, torch.Tensor]:
    """Meta's DINOv3 parameters (`qkv`, `mlp.w1`, ...) under the names of `features.models.dinov3.net.DINOv3ViT`.

    The checkpoint's `rope_embed.periods` is the same table as that network's, rounded to bfloat16; it is not used.
    """
    width = sd[prefix + "cls_token"].shape[-1]
    out = {
        "embeddings.cls_token": sd[prefix + "cls_token"],
        "embeddings.register_tokens": sd[prefix + "storage_tokens"],
        "embeddings.mask_token": torch.zeros(1, 1, width),
        "embeddings.patch_embeddings.weight": sd[prefix + "patch_embed.proj.weight"],
        "embeddings.patch_embeddings.bias": sd[prefix + "patch_embed.proj.bias"],
        "norm.weight": sd[prefix + "norm.weight"],
        "norm.bias": sd[prefix + "norm.bias"],
    }
    renamed = {
        "attn.proj": "attention.o_proj",
        "mlp.w1": "mlp.gate_proj",
        "mlp.w2": "mlp.up_proj",
        "mlp.w3": "mlp.down_proj",
        "norm1": "norm1",
        "norm2": "norm2",
    }
    for i in range(VIT_DEPTH):
        theirs, ours = f"{prefix}blocks.{i}.", f"layer.{i}."
        q, k, v = sd[theirs + "attn.qkv.weight"].chunk(3)
        # `bias_mask` zeroes the key bias (DINOv3's masked qkv bias)
        bq, _, bv = (sd[theirs + "attn.qkv.bias"] * sd[theirs + "attn.qkv.bias_mask"]).chunk(3)
        out[ours + "attention.q_proj.weight"], out[ours + "attention.q_proj.bias"] = q, bq
        out[ours + "attention.k_proj.weight"] = k
        out[ours + "attention.v_proj.weight"], out[ours + "attention.v_proj.bias"] = v, bv
        for source, target in renamed.items():
            for part in ("weight", "bias"):
                out[f"{ours}{target}.{part}"] = sd[f"{theirs}{source}.{part}"]
        out[ours + "layer_scale1.lambda1"] = sd[theirs + "ls1.gamma"]
        out[ours + "layer_scale2.lambda1"] = sd[theirs + "ls2.gamma"]
    return out
