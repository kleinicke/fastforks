"""GEM-X's body head on Apple MLX: the maths of `net.BodyHead`, hand-written, in float32.

Adapted from `NVlabs/GEM-X` (Apache-2.0, NVIDIA CORPORATION & AFFILIATES); sources and commit in `net`.
The arrays carry `net.BodyHead`'s parameter names, with the linear weights stored `[inputs, outputs]` (`prepare`).
The camera decode and CLIFF features are host arithmetic.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.mlx import mx
from fastforks.shared.mlx_vit import gelu

if TYPE_CHECKING:
    from collections.abc import Mapping

DEPTH = 6  # fixed: decoder layers
HEADS = 8  # fixed: attention heads
HEAD_DIM = 64  # fixed: per head
IDENTITY = 128  # fixed: SOMA identity coefficients
JOINTS = 77  # fixed: SOMA joints incl. the global orientation
MIN_CAMERA_SCALE = 0.25  # fixed: upstream's clamp of the crop camera scale
_EPS = 1e-5  # fixed: every LayerNorm of the head


def prepare(state: Mapping[str, np.ndarray]) -> dict[str, mx.array]:
    """`net.BodyHead`'s parameters as host arrays -> this network's arrays (linear weights transposed)."""
    out = {}
    for name, value in state.items():
        v = np.asarray(value, np.float32)
        if name.endswith(".weight") and v.ndim == 2:  # noqa: PLR2004 - a linear weight
            v = v.T
        out[name] = mx.array(np.ascontiguousarray(v))
    return out


def _linear(p: Mapping[str, mx.array], name: str, x: mx.array) -> mx.array:
    y = x @ p[name + ".weight"]
    bias = p.get(name + ".bias")
    return y if bias is None else y + bias


def _norm(p: Mapping[str, mx.array], name: str, x: mx.array) -> mx.array:
    return mx.fast.layer_norm(x, p[name + ".weight"], p[name + ".bias"], _EPS)


def _heads(x: mx.array) -> mx.array:
    return x.reshape(x.shape[0], x.shape[1], -1, HEAD_DIM).transpose(0, 2, 1, 3)


def _attend(q: mx.array, k: mx.array, v: mx.array) -> mx.array:
    y = mx.fast.scaled_dot_product_attention(q, k, v, scale=HEAD_DIM**-0.5)
    return y.transpose(0, 2, 1, 3).reshape(q.shape[0], q.shape[2], HEADS * HEAD_DIM)


def _readout(p: Mapping[str, mx.array], name: str, x: mx.array) -> mx.array:
    return _linear(p, name + ".2", gelu(_linear(p, name + ".0", x)))


def _rotations(six: mx.array) -> mx.array:
    """`net.rotation_matrices` of `[B, 77 * 6]` -> `[B, 77, 3, 3]`."""
    six = six.reshape(six.shape[0], JOINTS, 2, 3)

    def unit(v: mx.array) -> mx.array:
        return v / mx.maximum(mx.linalg.norm(v, axis=-1, keepdims=True), 1e-12)

    first = unit(six[:, :, 0])
    second = six[:, :, 1]
    second = unit(second - (first * second).sum(-1, keepdims=True) * first)
    a, b, c = first[..., 0], first[..., 1], first[..., 2]
    d, e, f = second[..., 0], second[..., 1], second[..., 2]
    third = mx.stack((b * f - c * e, c * d - a * f, a * e - b * d), -1)
    return mx.stack((first, second, third), -1)


def forward(p: Mapping[str, mx.array], context: mx.array, cliff: mx.array) -> dict[str, mx.array]:
    """`net.BodyHead.forward`: patch tokens `[B, h * w, 1280]`, CLIFF `[B, 3]` (float32) -> `GemBody`'s fields."""
    b = context.shape[0]
    init = [mx.broadcast_to(p[n], (b, p[n].shape[1])) for n in ("init_pose", "init_shape", "init_cam")]
    x = _linear(p, "init_to_token", mx.concatenate([*init, cliff], 1))[:, None] + p["pos_embedding"]
    for i in range(DEPTH):
        name = f"layers.{i}."
        qkv = _linear(p, name + "qkv", _norm(p, name + "self_norm", x))
        q, k, v = (_heads(t) for t in mx.split(qkv, 3, -1))
        x = x + _linear(p, name + "self_out", _attend(q, k, v))
        k, v = (_heads(t) for t in mx.split(_linear(p, name + "kv", context), 2, -1))
        q = _heads(_linear(p, name + "q", _norm(p, name + "cross_norm", x)))
        x = x + _linear(p, name + "cross_out", _attend(q, k, v))
        x = x + _linear(p, name + "down", gelu(_linear(p, name + "up", _norm(p, name + "mlp_norm", x))))
    token = x[:, 0]
    pose = _readout(p, "decpose", token) + init[0]
    shape = _readout(p, "decshape", token) + init[1]
    camera = _readout(p, "deccam", token) + init[2]
    camera = mx.concatenate((mx.maximum(camera[:, :1], MIN_CAMERA_SCALE), camera[:, 1:]), 1)
    return {
        "rotations": _rotations(pose),
        "identity": shape[:, :IDENTITY],
        "scales": mx.concatenate((mx.ones((b, 1)), shape[:, IDENTITY:]), 1),
        "camera": camera,
        "token": token,
    }
