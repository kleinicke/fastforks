"""LVFace on Apple MLX, hand-written: the descriptor of `model.Portable`.

The ViT of `model.LVFaceNet` (9 x 9 patch embedding, learned positions, pre-norm blocks with a ReLU6 MLP, a final
LayerNorm) and the feature head (`Linear -> BatchNorm1d -> Linear -> BatchNorm1d`, each BatchNorm folded into the
Linear in front of it in the conversion). The face crop is resized with matrix products (bilinear, no antialiasing)
and normalised in the run dtype; the descriptor is L2-normalised in float32. Tokens are `[B, 144, width]` (NLC).
"""

# ruff: noqa: ANN401 - the network's torch modules

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np

from fastforks._core.mlx import mx
from fastforks.shared import mlx_conv as mc
from fastforks.shared.swin_sr import mlx_net as swin

from . import model as tmodel

LAYOUT = "lvface-v1"
SOURCES = (Path(__file__), Path(mc.__file__), Path(swin.__file__), Path(tmodel.__file__))


class _Block:
    """`_Block`: `x + attn(norm1(x))`, `x + mlp(norm2(x))` (SDPA attention, ReLU6 MLP)."""

    def __init__(self, b: Any, heads: int, dtype: mx.Dtype) -> None:
        self.heads = heads
        self.norm1, self.norm2 = swin.layer_norm(b.norm1, dtype), swin.layer_norm(b.norm2, dtype)
        self.qkv, self.proj = swin.linear(b.attn.qkv, dtype), swin.linear(b.attn.proj, dtype)
        self.fc1, self.fc2 = swin.linear(b.mlp.fc1, dtype), swin.linear(b.mlp.fc2, dtype)

    def __call__(self, x: mx.array) -> mx.array:
        n, t, c = x.shape
        qkv = swin.dense(self.norm1(x), *self.qkv).reshape(n, t, 3, self.heads, c // self.heads)
        q, k, v = (qkv[:, :, i].transpose(0, 2, 1, 3) for i in range(3))
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=(c // self.heads) ** -0.5)
        x = x + swin.dense(y.transpose(0, 2, 1, 3).reshape(n, t, c), *self.proj)
        h = mx.clip(swin.dense(self.norm2(x), *self.fc1), 0, 6)
        return x + swin.dense(h, *self.fc2)


def _folded(lin: Any, bn: Any, dtype: mx.Dtype) -> tuple[mx.array, mx.array]:
    """A bias-free `nn.Linear` and the `BatchNorm1d` after it (eval) as (`[in, out]` weight, bias)."""

    def scale() -> np.ndarray:
        return bn.weight.detach().double().numpy() / np.sqrt(bn.running_var.detach().double().numpy() + bn.eps)

    w = swin.derived(
        (lin.weight.shape[1], lin.weight.shape[0]), dtype, lambda: lin.weight.detach().double().numpy().T * scale()
    )
    shift = swin.derived(
        (lin.weight.shape[0],),
        dtype,
        lambda: bn.bias.detach().double().numpy() - bn.running_mean.detach().double().numpy() * scale(),
    )
    return w, shift


class Engine:
    """The LVFace network of one loaded model: `[B, 3, H, W]` float32 in `[0, 1]` -> unit descriptors `[B, dim]`."""

    def __init__(
        self, net: tmodel.LVFaceNet, dtype: str, size: int, norm: tuple[tuple[float, ...], tuple[float, ...]]
    ) -> None:
        """The arrays of the torch `LVFaceNet` (or its meta skeleton on a cache hit)."""
        dt = getattr(mx, dtype)
        self.dtype, self.size = dt, size
        self.mean = mx.array(norm[0], dtype=mx.float32)
        self.std = mx.array(norm[1], dtype=mx.float32)
        self.embed = mc.Conv(net.patch_embed.proj, dt)
        self.pos = swin.arr(net.pos_embed, dt)
        heads = int(cast("Any", net.blocks[0]).attn.heads)
        self.blocks = [_Block(b, heads, dt) for b in net.blocks]
        self.norm = swin.layer_norm(net.norm, dt)
        lin1, bn1, lin2, bn2 = net.feature
        self.f1, self.f2 = _folded(lin1, bn1, dt), _folded(lin2, bn2, dt)
        self._run = mx.compile(self._descriptors)

    def _features(self, x: mx.array) -> mx.array:
        """Raw features `[B, dim]` of the normalised NHWC crop."""
        x = self.embed(x)
        n = x.shape[0]
        x = x.reshape(n, -1, x.shape[-1]) + self.pos
        for b in self.blocks:
            x = b(x)
        x = self.norm(x).reshape(n, -1)
        return swin.dense(swin.dense(x, *self.f1), *self.f2)

    def _descriptors(self, image: mx.array) -> mx.array:
        """Resize, normalise, the network and the L2 normalisation, as one compiled graph."""
        x = mc.resize(image.transpose(0, 2, 3, 1), (self.size, self.size), align_corners=False)
        f = self._features(((x - self.mean) / self.std).astype(self.dtype)).astype(mx.float32)
        return f / mx.maximum(mx.sqrt(mx.sum(f * f, axis=-1, keepdims=True)), 1e-12)

    def __call__(self, image: mx.array) -> mx.array:
        """The unit descriptors of the NCHW float32 batch (evaluated)."""
        out = self._run(image)
        mx.eval(out)
        return out
