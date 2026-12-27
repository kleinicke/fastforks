"""The GNM Prediction networks (`net.py`) in Apple MLX: encoder, landmark decoder and mesh decoder.

Weights by the torch modules' names, matrices as `[in, out]`, the ViT in `shared.mlx_vit`'s layout. The ViT runs block
by block, the small network's convolutions compiled; the positions add up in float32.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.mlx import mx, sized_compile
from fastforks.kernels.graph_mlx import ops
from fastforks.shared import mlx_vit
from fastforks.shared.mlx_convcore import conv1x1

from . import weights
from .params import EPS

if TYPE_CHECKING:
    from pathlib import Path

    from .params import Params

    Arrays = dict[str, mx.array]

LAYOUT = "gnm-v1"
VIT_HEADS, CONV_HEADS = 16, 8  # fixed: architecture
FACES = 4  # fixed: faces per network call (memory bound; the time per face is the same)
_FREQUENCIES = tuple(10 ** (i / 6) for i in range(8))  # fixed: architecture (camera embedding, 1 to 14.68)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # fixed: ImageNet normalisation


def arrays(path: Path, p: Params) -> Arrays:
    """Google's file -> the float32 arrays of `Network`."""
    state = weights.read(path, p)
    vit = {k.removeprefix("vit."): state.pop(k) for k in list(state) if k.startswith("vit.")}
    out = {f"vit.{k}": v for k, v in mlx_vit.dinov2_params(vit, mlx_vit.PATCH).items()} if vit else {}
    if vit:
        table = mx.concatenate([out.pop("vit.pos.cls"), out.pop("vit.pos.grid") + out.pop("vit.patch.bias")])
        out["vit.table"] = table
    for name in list(state):
        v = state.pop(name)
        if name.startswith("encoder.convs.") and v.ndim == 4:  # noqa: PLR2004 - OIHW
            if name.endswith("depthwise.weight"):
                v = v[:, 0].transpose(1, 2, 0)
            else:
                v = v.transpose(0, 2, 3, 1) if v.shape[-1] > 1 else v[:, :, 0, 0].T
        elif name.endswith(".weight") and v.ndim == 2:  # noqa: PLR2004 - a matrix
            v = v.T
        out[name] = mx.array(np.ascontiguousarray(v))
    return out


def camera_features(cameras: np.ndarray, size: int) -> np.ndarray:
    """The 48 Fourier features of the crops' cameras `[B, 3, 3]` (float32 pixels of the crop)."""
    f = np.stack((cameras[:, 0, 0], cameras[:, 1, 1], cameras[:, 0, 0]), -1)
    half = np.float32(size / 2)
    centre = np.stack((half - cameras[:, 0, 2], half - cameras[:, 1, 2], np.full_like(f[:, 0], size)), -1)
    x = (centre / f)[:, None] * np.array(_FREQUENCIES, np.float32)[:, None]
    return np.stack((np.sin(x), np.cos(x)), -1).reshape(len(f), -1)


def _split(x: mx.array, heads: int) -> mx.array:
    return x.reshape(*x.shape[:2], heads, -1).transpose(0, 2, 1, 3)


class Network:
    """The encoder and the decoder of `p` in the dtype of the arrays `a`."""

    def __init__(self, a: Arrays, p: Params, dtype: str) -> None:
        """Take the converted arrays."""
        self.p, self.dtype = p, getattr(mx, dtype)
        self.vit = {k.removeprefix("vit."): a.pop(k) for k in list(a) if k.startswith("vit.")}
        self.a = a
        self.depth = mlx_vit.depth_of(self.vit) if self.vit else 0
        self.convs = sized_compile(self._convs)
        self.decode = self._landmarks if p.head == "landmarks" else self._mesh

    def _linear(self, name: str, x: mx.array) -> mx.array:
        weight, bias = self.a[f"{name}.weight"], self.a.get(f"{name}.bias")
        return x @ weight if bias is None else mx.addmm(bias, x, weight)

    def _norm(self, name: str, x: mx.array) -> mx.array:
        return ops.auto_layer_norm(x, self.a[f"{name}.weight"], self.a[f"{name}.bias"], EPS)

    def _attend(self, name: str, q: mx.array, context: mx.array, heads: int) -> mx.array:
        """Queries `[B, H, N, d]` on `context` `[B, M, D]`, through the output projection."""
        k, v = (_split(self._linear(f"{name}.{part}", context), heads) for part in "kv")
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=q.shape[-1] ** -0.5)
        return self._linear(f"{name}.out", y.transpose(0, 2, 1, 3).reshape(*y.shape[::2], -1))

    def _attention(self, name: str, x: mx.array, context: mx.array | None = None, heads: int = 0) -> mx.array:
        """A pre-norm attention block: on `x` itself, or on `context`."""
        heads = heads or self.p.heads
        y = self._norm(f"{name}.norm", x)
        context = y if context is None else self._norm(f"{name}.norm_context", context)
        return x + self._attend(f"{name}.attn", _split(self._linear(f"{name}.attn.q", y), heads), context, heads)

    def _first(self, name: str, context: mx.array) -> mx.array:
        """A decoder's first cross-attention: constant queries read `context`."""
        q = self.a[f"{name}.query"]
        q = mx.broadcast_to(q, (len(context), *q.shape[1:]))
        return self._attend(name, q, self._norm(f"{name}.norm", context), self.p.heads) + self.a[f"{name}.residual"]

    def _mlp(self, name: str, x: mx.array, *, from_normed: bool = False) -> mx.array:
        """`x + mlp(norm(x))`; `from_normed`: the residual is the normalised input."""
        y = self._norm(f"{name}.norm", x)
        out = self._linear(f"{name}.fc2", mlx_vit.gelu_tanh(self._linear(f"{name}.fc1", y)))
        return (y if from_normed else x) + out

    def _convs(self, x: mx.array) -> mx.array:
        """The small network's convolutions: normalised NHWC crops -> `[B, D, 10, 10]`."""
        a = self.a
        after = [(0, 0), (0, 1), (0, 1), (0, 0)]  # TensorFlow's SAME padding at stride 2
        relu = partial(mx.maximum, 0)
        name = "encoder.convs.stem"
        x = relu(mx.conv2d(mx.pad(x, after), a[f"{name}.weight"], stride=2) + a[f"{name}.bias"])
        i = 0
        while f"encoder.convs.stages.{i}.expand.weight" in a:
            name = f"encoder.convs.stages.{i}"
            y = relu(conv1x1(x, a[f"{name}.expand.weight"], a[f"{name}.expand.bias"]))
            w, b = a[f"{name}.depthwise.weight"], a[f"{name}.depthwise.bias"]
            if i in _SHRINK:
                y = ops.depthwise(mx.pad(y, after), w, b, (2, 2), (0, 0), (1, 1))
            else:
                y = ops.depthwise(y, w, b, (1, 1), (1, 1), (1, 1))
            y = conv1x1(relu(y), a[f"{name}.project.weight"], a[f"{name}.project.bias"])
            x = x + y if x.shape == y.shape else y
            i += 1
        r = a["encoder.resample"]
        return r.T @ (x.transpose(0, 3, 1, 2) @ r)

    def tokens(self, crops: mx.array) -> mx.array:
        """Crops `[B, 3, S, S]` in 0..1 -> image tokens `[B, M, D]`."""
        mean, std = (mx.array(v, mx.float32)[:, None, None] for v in (MEAN, STD))
        x = ((crops - mean) / std).astype(self.dtype)
        if self.vit:
            v = self.vit
            t = mlx_vit._embed(v, x, v["table"])  # noqa: SLF001 - the shared ViT's embedding
            t, _ = mlx_vit.blocks(v, self.depth, VIT_HEADS, EPS, t, (), act=mlx_vit.gelu_tanh, bounded=True)
            return ops.auto_layer_norm(t, v["norm.weight"], v["norm.bias"], EPS)
        x = self.convs(x.transpose(0, 2, 3, 1))
        x = x.reshape(*x.shape[:2], -1).transpose(0, 2, 1)
        for i in range(2):
            x = self._mlp(f"encoder.blocks.{i}.1", self._attention(f"encoder.blocks.{i}.0", x, heads=CONV_HEADS))
        return x

    def _landmarks(self, tokens: mx.array) -> tuple[mx.array, ...]:
        """`net.LandmarkDecoder`: positions `[B, 729, 2]` and log variances `[B, 729, 1]`, float32."""
        d = "decoder."
        tokens = mlx_vit.gelu_tanh(self._linear(d + "neck", tokens))
        extra = self._mlp(d + "tokens_mlp", self._first(d + "tokens", tokens), from_normed=True)
        for i in range(2):
            extra = self._mlp(f"{d}blocks.{i}.1", self._attention(f"{d}blocks.{i}.0", extra))
        context = mx.concatenate([extra, tokens], 1)
        x = self._mlp(d + "landmarks_mlp", self._first(d + "landmarks", context), from_normed=True)
        y = self._norm(d + "norms.0", x)
        position = self._linear(d + "steps.0", y).astype(mx.float32)
        for i in range(self.p.layers):
            x = self._mlp(f"{d}layers.{i}.1", self._attention(f"{d}layers.{i}.0", x, context), from_normed=True)
            y = self._norm(f"{d}norms.{i + 1}", x)
            position = position + self._linear(f"{d}steps.{i + 1}", y).astype(mx.float32)
        return position, self._linear(d + "log_variance", y).astype(mx.float32)

    def _mesh(self, tokens: mx.array, camera: mx.array) -> tuple[mx.array, ...]:
        """`net.MeshDecoder`: 6D rotations, raw translation, identity, expression (float32)."""
        d = "decoder."
        c = self._norm(d + "camera.1", self._linear(d + "camera.0", camera.astype(self.dtype)))
        c = self._linear(d + "camera.3", mlx_vit.gelu_tanh(c))
        context = mx.concatenate([c[:, None], tokens], 1)
        x = self._mlp(d + "tokens_mlp", self._first(d + "tokens", context))
        for i in range(self.p.layers):
            x = self._attention(f"{d}layers.{i}.0", x)
            x = self._mlp(f"{d}layers.{i}.2", self._attention(f"{d}layers.{i}.1", x, context))
        x = self._norm(d + "norm", x)
        heads = ("rotations", "translation", "identity", "expression")
        return tuple(self._linear(d + head, x[:, i]).astype(mx.float32) for i, head in enumerate(heads, 4))

    def __call__(self, crops: mx.array, *extra: mx.array) -> np.ndarray:
        """Crops in 0..1 (and the camera features) -> the decoder's outputs side by side, `FACES` at a time."""
        out = []
        for i in range(0, len(crops), FACES):
            part = self.decode(self.tokens(crops[i : i + FACES]), *(e[i : i + FACES] for e in extra))
            out.append(np.array(mx.concatenate(list(part), -1)))
        return np.concatenate(out)


_SHRINK = (0, 3, 6)  # fixed: architecture (the bottlenecks of stride 2)
