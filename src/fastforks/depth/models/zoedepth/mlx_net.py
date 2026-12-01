"""ZoeDepth NK on Apple MLX: the MiDaS BEiT-L core (`shared/midas_beit/mlx_net`) and the metric bins heads.

`Engine.__call__` takes normalised `[B, 3, h, w]` images (both sides multiples of 32) and returns the metric depth
`[B, h, w]` in float32, every pass routed on its own to the NYU (10 m) or the KITTI (80 m) head by the domain classifier
(`conv2`, the patch transformer's class token, `mlp_classifier`).

The core runs in the run dtype; the bins head (small 1x1 convolutions, the attractors, the binomial distribution)
runs in float32, where the bin centres (up to 80) and the logarithms keep their precision. Prepared once, at conversion:
- every 1x1 convolution as a `[in, out]` matrix; the classifier's `in_proj` split into q, k, v is left to MLX's fused
  attention (a packed `[128, 384]` matrix);
- `1 / HEAD_SCALE` folded into the columns of the distribution's first matrix that read the core's `out_conv` map (the
  core keeps that map `HEAD_SCALE` times smaller so fp16 stays finite).

Upstream's attractor layers never pass `alpha` and `gamma` on (the `inv_attractor` defaults, 300 and 2, apply), and
every layer has 16 attractors (`n_attractors` is the bin count slot there); the arrays tell the count.
"""

from __future__ import annotations

import functools
import math
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core import mlx as mlx_core
from fastforks._core.mlx import mx
from fastforks._core.np_checkpoint import f64
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared.midas_beit import mlx_net as midas
from fastforks.shared.mlx_vit import gelu

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch

LAYOUT = "v2"  # version of `prepare`'s parameter layout (for the conversion cache's file name)
HEADS = ("nyu", "kitti")  # domain classifier classes
EMBED = 128  # bin embedding and patch transformer width
TRANSFORMER_HEADS = 4
LAYERS = 4
ALPHA, GAMMA = 300.0, 2  # `inv_attractor`'s defaults (upstream calls it without them)
MIN_TEMP, MAX_TEMP = 0.0212, 50.0
P_EPS = 1e-4  # `ConditionalLogBinomial.p_eps` and `LogBinomial.forward`'s clamp
PREFIX = "core.core."  # the MiDaS core inside the checkpoint


def fp32(k: str) -> bool:
    """Arrays kept in float32: the bins head and what the core keeps."""
    return k.startswith("z.") or midas.fp32(k)


def _mat(w: np.ndarray) -> np.ndarray:
    """A 1x1 convolution's `[out, in, 1, 1]` weight (or a linear's `[out, in]`) as `[in, out]`."""
    return w.reshape(w.shape[0], -1).T


def prepare(state: dict[str, torch.Tensor]) -> dict[str, mx.array]:
    """Checkpoint tensors (ZoeDepth names) -> the float32 arrays of `Engine`; takes them out of `state`."""
    out = midas.prepare(state, PREFIX)

    def put(k: str, v: np.ndarray) -> None:
        out["z." + k] = mx.array(np.ascontiguousarray(v, dtype=np.float32))

    def take(k: str) -> np.ndarray:
        return f64(state.pop(k))

    def conv(dst: str, src: str) -> None:
        put(dst + ".w", _mat(take(src + ".weight")))
        put(dst + ".b", take(src + ".bias"))

    conv("conv2", "conv2")
    conv("embed", "patch_transformer.embedding_convPxP")
    for i in range(LAYERS):
        s = f"patch_transformer.transformer_encoder.layers.{i}."
        put(f"t{i}.qkv.w", take(s + "self_attn.in_proj_weight").T)
        put(f"t{i}.qkv.b", take(s + "self_attn.in_proj_bias"))
        conv(f"t{i}.out", s + "self_attn.out_proj")
        conv(f"t{i}.ff1", s + "linear1")
        conv(f"t{i}.ff2", s + "linear2")
        for n in ("norm1", "norm2"):
            put(f"t{i}.{n}.w", take(f"{s}{n}.weight"))
            put(f"t{i}.{n}.b", take(f"{s}{n}.bias"))
    conv("cls0", "mlp_classifier.0")
    conv("cls1", "mlp_classifier.2")
    conv("seed_proj.0", "seed_projector._net.0")
    conv("seed_proj.1", "seed_projector._net.2")
    for j in range(4):
        conv(f"proj{j}.0", f"projectors.{j}._net.0")
        conv(f"proj{j}.1", f"projectors.{j}._net.2")
    scale = 1 / midas.HEAD_SCALE
    for name in HEADS:
        conv(f"{name}.seed0", f"seed_bin_regressors.{name}._net.0")
        conv(f"{name}.seed1", f"seed_bin_regressors.{name}._net.2")
        for j in range(4):
            conv(f"{name}.att{j}.0", f"attractors.{name}.{j}._net.0")
            conv(f"{name}.att{j}.1", f"attractors.{name}.{j}._net.2")
        c = f"conditional_log_binomial.{name}."
        w = take(c + "mlp.0.weight")[:, :, 0, 0].T  # [32 + 128, hidden]
        n_last = w.shape[0] - EMBED
        put(f"{name}.clb0a.w", w[:n_last] * scale)  # the core's out_conv map
        put(f"{name}.clb0b.w", w[n_last:])  # the bin embedding
        put(f"{name}.clb0.b", take(c + "mlp.0.bias"))
        conv(f"{name}.clb1", c + "mlp.2")
        state.pop(c + "log_binomial_transform.k_idx", None)
        state.pop(c + "log_binomial_transform.K_minus_1", None)
    return out


def _lin(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    return mx.addmm(p[f"z.{k}.b"], x, p[f"z.{k}.w"])


def _softplus(x: mx.array) -> mx.array:
    return mx.maximum(x, 0) + mx.log1p(mx.exp(-mx.abs(x)))


def _pos(s: int) -> np.ndarray:
    """`PatchTransformerEncoder.positional_encoding_1d`: `[s, EMBED]` sines then cosines."""
    pos = np.arange(s, dtype=np.float32)[:, None]
    div = np.exp(np.arange(0, EMBED, 2, dtype=np.float32) * np.float32(-math.log(10000.0) / EMBED))
    ang = pos * div[None]
    return np.concatenate([np.sin(ang), np.cos(ang)], axis=1).astype(np.float32)


def _layer(p: dict[str, mx.array], i: int, x: mx.array) -> mx.array:
    """`nn.TransformerEncoderLayer` (post-norm, ReLU) on `[B, S, E]`."""
    b, s, e = x.shape
    d = e // TRANSFORMER_HEADS
    qkv = _lin(p, f"t{i}.qkv", x).reshape(b, s, 3, TRANSFORMER_HEADS, d).transpose(2, 0, 3, 1, 4)
    o = mlx_core.attention(qkv[0], qkv[1], qkv[2], scale=d**-0.5).transpose(0, 2, 1, 3).reshape(b, s, e)
    x = auto_layer_norm(x + _lin(p, f"t{i}.out", o), p[f"z.t{i}.norm1.w"], p[f"z.t{i}.norm1.b"], 1e-5)
    h = _lin(p, f"t{i}.ff2", mx.maximum(_lin(p, f"t{i}.ff1", x), 0))
    return auto_layer_norm(x + h, p[f"z.t{i}.norm2.w"], p[f"z.t{i}.norm2.b"], 1e-5)


def domain(p: dict[str, mx.array], x: mx.array) -> mx.array:
    """`conv2` output `x` `[B, h, w, 256]` -> the domain logits `[B, 2]` (class token of the patch transformer)."""
    b, h, w, _ = x.shape
    t = _lin(p, "embed", x.reshape(b, h * w, -1))
    t = mx.concatenate([mx.zeros((b, 1, EMBED), t.dtype), t], axis=1) + mx.array(_pos(h * w + 1))
    for i in range(LAYERS):
        t = _layer(p, i, t)
    return _lin(p, "cls1", mx.maximum(_lin(p, "cls0", t[:, 0]), 0))


def _mlp(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    """`Conv1x1 - ReLU - Conv1x1` (`k.0`, `k.1`): the projectors."""
    return _lin(p, f"{k}.1", mx.maximum(_lin(p, f"{k}.0", x), 0))


@functools.partial(mx.compile, shapeless=True)
def _attract(a: mx.array, b: mx.array) -> mx.array:
    """Mean over the attractors `a[..., i]` of `inv_attractor(a_i - b)` (`dx / (1 + alpha dx ** gamma)`)."""
    dx = a[..., :, None] - b[..., None, :]
    return mx.mean(dx / (1 + ALPHA * dx**GAMMA), axis=-2)


def _binomial(p: mx.array, t: mx.array, terms: mx.array, centers: mx.array) -> mx.array:
    """`sum(softmax((log binom + k log p + (K-1-k) log (1-p)) / t) * centers)` over the bins (last axis).

    `terms`: `[3, bins]`, `log_binom(K - 1, k)`, `k` and `K - 1 - k`.
    """
    x = mx.clip(p, P_EPS, 1.0)[..., None]
    one_minus = mx.clip(1 - p, P_EPS, 1.0)[..., None]
    y = (terms[0] + terms[1] * mx.log(x) + terms[2] * mx.log(one_minus)) / t[..., None]
    return mx.sum(mx.softmax(y, axis=-1) * centers, axis=-1)


_binomial_fused = mx.compile(_binomial, shapeless=True)


def _binom_terms(bins: int) -> mx.array:
    """`log_binom(K - 1, k)` (Stirling, as upstream in float32), `k` and `K - 1 - k` as `[bins]` arrays."""
    k = np.arange(bins, dtype=np.float32)
    n = np.float32(bins - 1) + np.float32(1e-7)
    ke = k + np.float32(1e-7)
    c = n * np.log(n) - ke * np.log(ke) - (n - ke) * np.log(n - ke + np.float32(1e-7))
    return mx.array(np.stack([c, k, np.float32(bins - 1) - k]).astype(np.float32))


def _bins(  # noqa: PLR0913, PLR0917 - the head's pieces
    p: dict[str, mx.array],
    name: str,
    x: mx.array,
    last: mx.array,
    blocks: list[mx.array],
    up: Callable[[mx.array, int, int], mx.array],
) -> mx.array:
    """`ZoeDepthNK._metric` for passes routed to head `name`; float32 NHWC in, metric depth `[B, H, W]` out."""
    b_prev = _softplus(_lin(p, f"{name}.seed1", mx.maximum(_lin(p, f"{name}.seed0", x), 0)))
    prev_emb = _mlp(p, "seed_proj", x)
    for j, block in enumerate(blocks):
        emb = _mlp(p, f"proj{j}", block)
        h, w = emb.shape[1:3]
        a = _softplus(_lin(p, f"{name}.att{j}.1", mx.maximum(_lin(p, f"{name}.att{j}.0", emb + up(prev_emb, h, w)), 0)))
        b_prev = up(b_prev, h, w)
        b_prev = b_prev + _attract(a, b_prev)
        prev_emb = emb
    size = last.shape[1:3]
    centers = up(b_prev, *size)
    hidden = mx.addmm(p[f"z.{name}.clb0.b"], last, p[f"z.{name}.clb0a.w"])
    hidden = hidden + up(prev_emb @ p[f"z.{name}.clb0b.w"], *size)  # the 1x1 commutes with the bilinear resize
    pt = _softplus(_lin(p, f"{name}.clb1", gelu(hidden)))
    pa, pb, ta, tb = pt[..., 0], pt[..., 1], pt[..., 2], pt[..., 3]
    prob = (pa + P_EPS) / (pa + P_EPS + pb + P_EPS)
    temp = (MAX_TEMP - MIN_TEMP) * ((ta + P_EPS) / (ta + P_EPS + tb + P_EPS)) + MIN_TEMP
    return _binomial_fused(prob, temp, _binom_terms(centers.shape[-1]), centers)


class Engine:
    """The MLX network of one loaded model: the MiDaS core and the metric heads."""

    def __init__(self, p32: dict[str, mx.array], dtype: str) -> None:
        """Split the head's float32 arrays off `p32` (emptied) and build the core in the run dtype."""
        self.z = {k: p32.pop(k) for k in [k for k in p32 if k.startswith("z.")]}
        mx.eval(self.z)
        self.core = midas.Engine(p32, dtype)

    def route(self, feats: list[mx.array]) -> tuple[mx.array, list[int]]:
        """`conv2` of `layer4_rn` and each pass's head index (a host read of the small classifier output)."""
        x = _lin(self.z, "conv2", feats[1].astype(mx.float32))
        route = mx.argmax(domain(self.z, x), axis=-1)
        mx.eval(route)
        return x, route.tolist()

    def __call__(self, x: mx.array) -> mx.array:
        """Normalised `[B, 3, h, w]` -> metric depth `[B, H, W]`, float32 (`H x W` the core's `out_conv` size)."""
        feats = self.core.features(x)
        xs, route = self.route(feats)
        last = feats[0].astype(mx.float32)
        blocks = [f.astype(mx.float32) for f in feats[2:]]
        up = midas.resize
        outs: list[tuple[list[int], mx.array]] = []
        for k, name in enumerate(HEADS):
            idx = [i for i, r in enumerate(route) if r == k]
            if not idx:
                continue
            sel = mx.array(idx)
            args = (xs, last, blocks) if len(idx) == len(route) else (xs[sel], last[sel], [b[sel] for b in blocks])
            outs.append((idx, _bins(self.z, name, *args, up)))
        if len(outs) == 1:
            return outs[0][1]
        order = [i for idx, _ in outs for i in idx]
        merged = mx.concatenate([o for _, o in outs])
        return merged[mx.array(np.argsort(order))]


__all__ = ["LAYOUT", "Engine", "fp32", "prepare"]
