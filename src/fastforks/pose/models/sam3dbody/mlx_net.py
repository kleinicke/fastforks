"""SAM 3D Body's networks on Apple MLX (`device="mlx"`): the maths of `net`, hand-written.

The backbone is DINOv3 ViT-H+ of `features.models.dinov3.mlx_net` (in the run dtype); the prompt encoder, the two
decoders and their heads run float32, as everywhere. Features are channels-last token lists `[P, 1024, 1280]`.

`Decoders.run` is `net.SAM3DBody.decode`: after every layer the pose token is read out on the GPU (the heads), the
body model and camera run on the host (`predict`, NumPy), and the keypoint tokens are updated from the result.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import convert_cached, mx
from fastforks.features.models.dinov3 import mlx_net as dinov3
from fastforks.features.models.dinov3.config import CONFIGS, PATCH, REGISTERS, rope_table_host
from fastforks.shared.mlx_vit import gelu, rope_tables

from .params import (
    BEHIND,
    CROP_EDGE,
    DEPTH,
    GRID,
    HEAD_DIM,
    HEADS,
    INVALID,
    KEYPOINTS,
    PELVIS,
    POSE_TOKEN,
    PREVIOUS,
    PROMPTS,
    RAY_BANDS,
    RAY_MAX_FREQUENCY,
    SIZE,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastforks.pose._runner import Context

LAYOUT = "v2"  # version of the converted arrays (this file's and the DINOv3 converter's hashes join it)
ARCH = "vith16plus"
STREAM_SCALE = 8.0  # fixed: the fp16 residual stream of ViT-H+ runs past 65504 without it (as `features` DINOv3)
VIT = "vit."  # the backbone's arrays (run dtype); everything else is stored float32
_BACKBONE = "backbone."
_PERIODS = "rope_periods"  # the checkpoint's RoPE periods (stored float32)
_EPS = 1e-6  # fixed: every LayerNorm of the decoders
_UNUSED = ("hand_cls_embed.", "prompt_encoder.mask_downscaling.")  # no class output, no mask prompt


def _is_linear(name: str, shapes: dict[str, tuple[int, ...]]) -> bool:
    """Whether `<name>.weight` belongs to a linear layer (it has a bias next to it)."""
    return name.endswith(".weight") and len(shapes[name]) == 2 and name[: -len("weight")] + "bias" in shapes  # noqa: PLR2004


def load_arrays(ctx: Context) -> dict[str, mx.array]:
    """The backbone (`vit.`, run dtype) and everything behind it (float32), from the conversion cache."""
    scale = STREAM_SCALE if ctx.dtype == "float16" else 1.0

    def build() -> tuple[dict[str, mx.array], dict[str, Any]]:
        from fastforks.features.models.dinov3.native import backbone_periods, backbone_state  # noqa: PLC0415 - torch

        sd = ctx.state_dict(0, strip="")
        out = {VIT + k: v for k, v in dinov3.divide_stream(dinov3.prepare(backbone_state(sd)), scale).items()}
        out[_PERIODS] = mx.array(backbone_periods(sd).numpy())
        heads = {k: v for k, v in sd.items() if not k.startswith(_BACKBONE) and not k.startswith(_UNUSED)}
        shapes = {k: tuple(v.shape) for k, v in heads.items()}
        for name, t in heads.items():
            if t.is_floating_point():
                v = t.float().numpy()
                if _is_linear(name, shapes):
                    v = v.T
                elif ".conv.weight" in name:
                    v = v.reshape(v.shape[0], -1).T  # a 1x1 convolution as one matmul
                elif name.endswith("keypoint_mapping"):
                    v = v[:KEYPOINTS]
            else:
                v = t.long().numpy()
            out[name] = mx.array(np.ascontiguousarray(v))
        return out, {}

    layout = LAYOUT if scale == 1.0 else f"{LAYOUT}-s{scale:g}"
    return convert_cached(
        ctx,
        layout,
        build,
        dtype=ctx.dtype,
        fp32=lambda k: not k.startswith(VIT),
        sources=(Path(__file__), Path(dinov3.__file__)),
    ).arrays


class Backbone:
    """DINOv3 ViT-H+ on the crops: normalised `[P, 3, 512, 512]` -> float32 tokens `[P, 1024, 1280]`."""

    def __init__(self, arrays: dict[str, mx.array], dtype: str) -> None:
        """`arrays`: `load_arrays`."""
        self.cfg = CONFIGS[ARCH]
        self.p = {k[len(VIT) :]: v for k, v in arrays.items() if k.startswith(VIT)}
        self.scale = STREAM_SCALE if dtype == "float16" else 1.0
        cfg = self.cfg
        cells = SIZE // PATCH
        periods = np.array(arrays[_PERIODS])
        cos, sin = rope_table_host(cells, cells, cfg.hidden_size // cfg.num_heads, cfg.rope_theta, periods)
        self.rope = tuple(
            a.astype(getattr(mx, dtype)) for a in rope_tables(mx.array(cos), mx.array(sin), 1 + REGISTERS)
        )

    def __call__(self, x: mx.array) -> mx.array:
        """One chunk of crops, evaluated."""
        out = dinov3.forward(self.p, self.cfg, (), self.scale, x, *self.rope)[0][:, 1 + REGISTERS :]
        mx.eval(out)
        return out


def _position_embedding(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """`net.PositionEmbedding`: `[..., 2]` points in `[0, 1]` -> `[..., 2 F]`."""
    angles = np.float32(2 * math.pi) * ((2 * points - 1) @ matrix)
    return np.concatenate((np.sin(angles), np.cos(angles)), -1)


def _grid_embedding(matrix: np.ndarray) -> np.ndarray:
    """`net.PositionEmbedding.grid` as tokens `[1, 1024, 2 F]`."""
    c = (np.arange(GRID, dtype=np.float32) + np.float32(0.5)) / np.float32(GRID)
    y, x = np.meshgrid(c, c, indexing="ij")
    return _position_embedding(matrix, np.stack((x, y), -1)).reshape(1, GRID * GRID, -1)


def _fourier(rays: np.ndarray) -> np.ndarray:
    """`net.CameraEncoder`'s ray features: `[P, 2, 32, 32]` rays -> `[P, 1024, 99]`."""
    position = np.concatenate((rays, np.ones_like(rays[:, :1])), 1).transpose(0, 2, 3, 1)
    bands = np.linspace(1.0, RAY_MAX_FREQUENCY, RAY_BANDS, dtype=np.float32)
    angles = (position[..., None] * bands).reshape(*position.shape[:-1], -1) * np.float32(math.pi)
    out = np.concatenate((position, np.sin(angles), np.cos(angles)), -1)
    return out.reshape(rays.shape[0], GRID * GRID, -1)


def sample(features: mx.array, crop: np.ndarray, valid: np.ndarray) -> mx.array:
    """Bilinear samples `[P, K, C]` of token grids `[P, 1024, C]` at `crop` `[P, K, 2]` (x, y in -0.5 .. 0.5).

    `grid_sample` at `2 * crop` with zeros outside and `align_corners=False`; rows with `valid` `[P, K]` False are 0.
    """
    p, k = crop.shape[:2]
    pixel = (crop + np.float32(0.5)) * np.float32(GRID) - np.float32(0.5)
    pixel = np.clip(np.nan_to_num(pixel, nan=-2.0), -2.0, GRID + 1.0)
    low = np.floor(pixel)
    frac = pixel - low
    low = low.astype(np.int64)
    first = np.arange(p, dtype=np.int64)[:, None] * (GRID * GRID)
    index, weight = [], []
    for dy, wy in ((0, 1 - frac[..., 1]), (1, frac[..., 1])):
        y = low[..., 1] + dy
        for dx, wx in ((0, 1 - frac[..., 0]), (1, frac[..., 0])):
            x = low[..., 0] + dx
            inside = (x >= 0) & (x < GRID) & (y >= 0) & (y < GRID)
            index.append(first + np.clip(y, 0, GRID - 1) * GRID + np.clip(x, 0, GRID - 1))
            weight.append(wy * wx * (inside & valid))
    flat = features.reshape(-1, features.shape[-1])
    taken = mx.take(flat, mx.array(np.stack(index, -1).reshape(-1).astype(np.int32)), axis=0)
    w = mx.array(np.stack(weight, -1).astype(np.float32))[..., None]
    return (taken.reshape(p, k, 4, -1) * w).sum(2)


class Decoders:
    """Everything of the checkpoint behind the backbone, float32."""

    def __init__(self, arrays: dict[str, mx.array]) -> None:
        """`arrays`: `load_arrays`."""
        p = {k: v for k, v in arrays.items() if not k.startswith(VIT)}
        self.p = p
        pe = "prompt_encoder."
        points = [np.array(p[f"{pe}point_embeddings.{i}.weight"]) for i in range(KEYPOINTS)]
        invalid, none = (np.array(p[pe + n + ".weight"]) for n in ("invalid_point_embed", "not_a_point_embed"))
        self.prompt_table = np.concatenate([invalid, none, *points])  # labels INVALID, NOT_A_POINT, 0 ..
        matrices = {
            False: np.array(p[pe + "pe_layer.positional_encoding_gaussian_matrix"]),
            True: np.array(p["hand_pe_layer.positional_encoding_gaussian_matrix"]),
        }
        self.prompt_matrix = matrices[False]
        self.image_position = {hand: mx.array(_grid_embedding(m)) for hand, m in matrices.items()}
        self.no_mask = p[pe + "no_mask_embed.weight"]

    def linear(self, name: str, x: mx.array) -> mx.array:
        """`x @ <name>.weight + <name>.bias`."""
        return mx.addmm(self.p[name + ".bias"], x, self.p[name + ".weight"])

    def norm(self, name: str, x: mx.array) -> mx.array:
        """The LayerNorm `name` over the last axis."""
        return mx.fast.layer_norm(x, self.p[name + ".weight"], self.p[name + ".bias"], _EPS)

    def ffn(self, name: str, x: mx.array, act: Callable[[mx.array], mx.array] | None = None) -> mx.array:
        """`net.FFN`: two linear layers around ReLU (or `act`)."""
        h = self.linear(name + ".layers.0.0", x)
        return self.linear(name + ".layers.1", act(h) if act else mx.maximum(h, 0))

    def attention(self, name: str, query: mx.array, key: mx.array, value: mx.array) -> mx.array:
        """`net.Attention`."""
        b, n, _ = query.shape

        def split(part: str, x: mx.array) -> mx.array:
            h = self.linear(f"{name}.{part}", x)
            return h.reshape(h.shape[0], h.shape[1], HEADS, HEAD_DIM).transpose(0, 2, 1, 3)

        out = mx.fast.scaled_dot_product_attention(
            split("q_proj", query), split("k_proj", key), split("v_proj", value), scale=HEAD_DIM**-0.5
        )
        return self.linear(name + ".proj", out.transpose(0, 2, 1, 3).reshape(b, n, -1))

    def layer(  # noqa: PLR0913 - a decoder layer's inputs
        self, name: str, x: mx.array, image: mx.array, x_position: mx.array, image_position: mx.array, *, first: bool
    ) -> mx.array:
        """`net.DecoderLayer`."""
        position = self.norm(name + ".ln_pe_1", x_position)
        h = self.norm(name + ".ln1", x)
        q = h if first else h + position
        x = x + self.attention(name + ".self_attn", q, q, h)
        image = self.norm(name + ".ln2_2", image)
        key = image + self.norm(name + ".ln_pe_2", image_position)
        x = x + self.attention(name + ".cross_attn", self.norm(name + ".ln2_1", x) + position, key, image)
        return x + self.ffn(name + ".ffn", self.norm(name + ".ln3", x), gelu)

    def prompts(self, keypoints: np.ndarray) -> mx.array:
        """Prompt tokens `[B, N, DIM]` of keypoint prompts `[B, N, 3]` (x, y, label)."""
        label = keypoints[..., 2].astype(np.int64)
        position = _position_embedding(self.prompt_matrix, keypoints[..., :2])
        position = np.where(label[..., None] >= 0, position, np.float32(0))
        return self.linear("prompt_to_token", mx.array(position + self.prompt_table[label - INVALID]))

    def hand_boxes(self, tokens: mx.array) -> np.ndarray:
        """The two hand boxes `[B, 2, 4]` (centre x, y, w, h in 0..1) of the hand box tokens."""
        x = tokens
        for i in range(3):
            x = self.linear(f"bbox_embed.layers.{i}", mx.maximum(x, 0) if i else x)
        return np.array(mx.sigmoid(x))

    def run(  # noqa: PLR0913, PLR0917 - `net.SAM3DBody.decode`: one decoder pass
        self,
        features: mx.array,
        rays: np.ndarray,
        condition: np.ndarray,
        keypoints: np.ndarray,
        predict: Callable[[np.ndarray, np.ndarray], dict[str, np.ndarray]],
        previous: np.ndarray | None = None,
        *,
        hand: bool = False,
    ) -> tuple[mx.array, dict[str, np.ndarray]]:
        """(hand box tokens `[B, 2, DIM]`, the last read-out) of one decoder pass.

        Args:
            features: Backbone tokens `[B, 1024, 1280]`.
            rays: `[B, 2, 32, 32]`.
            condition: `[B, 3]`.
            keypoints: Prompts `[B, N, 3]`.
            predict: (pose parameters `[B, 519]`, camera `[B, 3]`) -> read-out with `keypoints_crop`, `depth` and
                `keypoints_3d`.
            previous: The estimate a prompt corrects `[B, 522]`; default: the initial one.
            hand: Use the hand branch.
        """
        s = "_hand" if hand else ""
        p = self.p
        b = features.shape[0]
        init_pose, init_camera = p[f"init_pose{s}.weight"], p[f"init_camera{s}.weight"]
        initial = mx.broadcast_to(mx.concatenate((init_pose, init_camera), -1), (b, init_pose.shape[1] + 3))
        token = self.linear(f"init_to_token_mhr{s}", mx.concatenate((mx.array(condition), initial), -1))[:, None]
        prior = initial if previous is None else mx.array(previous)
        prior = self.linear(f"prev_to_token_mhr{s}", prior)[:, None]
        prompts = self.prompts(keypoints)
        features = features + self.no_mask
        features = mx.concatenate((features, mx.array(_fourier(rays))), -1) @ p[f"ray_cond_emb{s}.conv.weight"]
        features = self.norm(f"ray_cond_emb{s}.norm", features)
        image_position = self.image_position[hand]

        def table(name: str) -> mx.array:
            w = p[name]
            return mx.broadcast_to(w, (b, *w.shape))

        tokens = mx.concatenate(
            (
                token,
                prior,
                prompts,
                table("hand_box_embedding.weight"),
                table(f"keypoint_embedding{s}.weight"),
                table(f"keypoint3d_embedding{s}.weight"),
            ),
            1,
        )
        boxes = PROMPTS + prompts.shape[1]
        at_2d = slice(boxes + 2, boxes + 2 + KEYPOINTS)
        at_3d = slice(boxes + 2 + KEYPOINTS, boxes + 2 + 2 * KEYPOINTS)
        position = mx.zeros_like(tokens)
        position[:, PREVIOUS:boxes] = mx.concatenate((prior, prompts), 1)

        def read(token: mx.array) -> dict[str, np.ndarray]:
            raw = self.ffn(f"head_pose{s}.proj", token) + init_pose
            camera = self.ffn(f"head_camera{s}.proj", token) + init_camera
            mx.eval(raw, camera)
            return predict(np.array(raw), np.array(camera))

        norm_final = f"decoder{s}.norm_final"
        for i in range(DEPTH):
            tokens = self.layer(f"decoder{s}.layers.{i}", tokens, features, position, image_position, first=i == 0)
            if i == DEPTH - 1:
                break
            out = read(self.norm(norm_final, tokens[:, POSE_TOKEN]))
            crop = out["keypoints_crop"]
            valid = (np.abs(crop) <= CROP_EDGE).all(-1) & (out["depth"] >= BEHIND)
            points = out["keypoints_3d"]
            points = points - points[:, list(PELVIS)].mean(1, keepdims=True)
            sampled = sample(features, crop, valid)
            tokens[:, at_2d] = tokens[:, at_2d] + self.linear(f"keypoint_feat_linear{s}", sampled)
            position[:, at_2d] = self.ffn(f"keypoint_posemb_linear{s}", mx.array(crop)) * mx.array(
                valid[..., None].astype(np.float32)
            )
            position[:, at_3d] = self.ffn(f"keypoint3d_posemb_linear{s}", mx.array(points))
        tokens = self.norm(norm_final, tokens)
        return tokens[:, boxes : boxes + 2], read(tokens[:, POSE_TOKEN])
