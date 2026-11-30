"""BoQ on Apple MLX (`device="mlx"`): the DINOv2 ViT-B/14 and the Bag-of-Queries aggregator in MLX array operations.

The maths of `model.py`. The backbone is `fastforks.shared.mlx_vit` (blocks evaluated one in flight, LayerScale folded
at conversion); the aggregator is written here: the patch tokens as an NHWC map through the 3x3
convolution, a LayerNorm,
then per BoQ block a post-norm transformer encoder layer (ReLU MLP) and the cross-attention of 64 learned queries.

Prepared once, at conversion (float64 in NumPy, stored in the run dtype): the queries' self-attention and norm
(`BoQBlock`'s image-independent part) and the cross-attention's query projection; K and V stay one packed GEMM.
The final linear layer and the L2 normalisation run in float32.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.mlx import converted, mx
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.retrieval._mlx import FP32, PATCH, Trunk, prepare_trunk, to_host
from fastforks.shared import mlx_vit

if TYPE_CHECKING:
    import torch

    from fastforks.retrieval._runner import Context

LAYOUT = "boq-v1"
LN_EPS = 1e-5  # torch.nn.LayerNorm (the aggregator)


def _ln(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    m = x.mean(-1, keepdims=True)
    return (x - m) / np.sqrt(((x - m) ** 2).mean(-1, keepdims=True) + LN_EPS) * w + b


def _queries(state: dict[str, torch.Tensor], i: int, heads: int) -> np.ndarray:
    """Block `i`'s queries after their self-attention and norm, then the cross-attention's query projection `[Q, C]`."""

    def get(k: str) -> np.ndarray:
        return state[f"aggregator.boqs.{i}.{k}"].double().numpy()

    q = get("queries")[0]
    c = q.shape[-1]
    w, b = get("self_attn.in_proj_weight"), get("self_attn.in_proj_bias")
    h = (q @ w.T + b).reshape(q.shape[0], 3, heads, c // heads).transpose(1, 2, 0, 3)  # [3, H, Q, D]
    s = h[0] @ h[1].transpose(0, 2, 1) / math.sqrt(c // heads)
    s = np.exp(s - s.max(-1, keepdims=True))
    o = ((s / s.sum(-1, keepdims=True)) @ h[2]).transpose(1, 0, 2).reshape(q.shape[0], c)
    q = _ln(
        q + o @ get("self_attn.out_proj.weight").T + get("self_attn.out_proj.bias"),
        get("norm_q.weight"),
        get("norm_q.bias"),
    )
    wc, bc = get("cross_attn.in_proj_weight"), get("cross_attn.in_proj_bias")
    return q @ wc[:c].T + bc[:c]


def prepare(state: dict[str, torch.Tensor]) -> dict[str, mx.array]:
    """Checkpoint tensors (`backbone.dino.*`, `aggregator.*`) -> the float32 arrays of this layout."""
    out = prepare_trunk(dict(state), "backbone.dino.")

    def put(k: str, v: np.ndarray) -> None:
        out[k] = mx.array(np.ascontiguousarray(v, dtype=np.float32))

    def get(k: str) -> np.ndarray:
        return state[f"aggregator.{k}"].double().numpy()

    put("agg.proj.weight", get("proj_c.weight").transpose(0, 2, 3, 1))  # OHWI
    put("agg.proj.bias", get("proj_c.bias"))
    put("agg.norm.weight", get("norm_input.weight"))
    put("agg.norm.bias", get("norm_input.bias"))
    depth = 1 + max(int(k.split(".")[2]) for k in state if k.startswith("aggregator.boqs."))
    c = get("proj_c.weight").shape[0]
    heads = c // 64
    for i in range(depth):
        e, a, b = f"boqs.{i}.encoder.", f"boqs.{i}.cross_attn.", f"agg.{i}."
        put(b + "qkv.weight", get(e + "self_attn.in_proj_weight").T)
        put(b + "qkv.bias", get(e + "self_attn.in_proj_bias"))
        put(b + "proj.weight", get(e + "self_attn.out_proj.weight").T)
        put(b + "proj.bias", get(e + "self_attn.out_proj.bias"))
        for n in ("norm1", "norm2"):
            put(f"{b}{n}.weight", get(f"{e}{n}.weight"))
            put(f"{b}{n}.bias", get(f"{e}{n}.bias"))
        for n in ("linear1", "linear2"):
            put(f"{b}{n}.weight", get(f"{e}{n}.weight").T)
            put(f"{b}{n}.bias", get(f"{e}{n}.bias"))
        put(b + "q", _queries(state, i, heads))
        put(b + "kv.weight", get(a + "in_proj_weight")[c:].T)
        put(b + "kv.bias", get(a + "in_proj_bias")[c:])
        put(b + "out.weight", get(a + "out_proj.weight").T)
        put(b + "out.bias", get(a + "out_proj.bias"))
        put(b + "norm_out.weight", get(f"boqs.{i}.norm_out.weight"))
        put(b + "norm_out.bias", get(f"boqs.{i}.norm_out.bias"))
    put("fc.weight", get("fc.weight").T)  # [depth * Q, row]
    put("fc.bias", get("fc.bias"))
    return out


class Engine:
    """The loaded network: the DINOv2 trunk and the aggregator's converted weights."""

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights."""
        p = converted(ctx, LAYOUT, lambda: prepare(ctx.state_dict()), dtype=ctx.dtype, fp32=FP32)
        self.trunk = Trunk(p, ctx.dtype)
        self.p = p
        mx.eval(self.p)
        self.agg_depth = 1 + max(int(k.split(".")[1]) for k in p if k.startswith("agg.") and k.split(".")[1].isdigit())
        self.agg_heads = p["agg.0.qkv.bias"].shape[0] // 3 // 64

    def _block(self, i: int, x: mx.array) -> tuple[mx.array, mx.array]:
        """BoQ block `i` on tokens `[B, N, C]` -> `(its queries' output [B, Q, C], the encoder's output tokens)`."""
        p, b = self.p, f"agg.{i}."
        dt = x.dtype
        a = mx.addmm(
            p[b + "proj.bias"],
            mlx_vit.attention(mx.addmm(p[b + "qkv.bias"], x, p[b + "qkv.weight"]), self.agg_heads),
            p[b + "proj.weight"],
        )
        x = auto_layer_norm(x + a, p[b + "norm1.weight"], p[b + "norm1.bias"], LN_EPS)
        h = mx.maximum(mx.addmm(p[b + "linear1.bias"], x, p[b + "linear1.weight"]), 0)
        x = auto_layer_norm(
            x + mx.addmm(p[b + "linear2.bias"], h, p[b + "linear2.weight"]),
            p[b + "norm2.weight"],
            p[b + "norm2.bias"],
            LN_EPS,
        )
        n, c, nq = x.shape[0], x.shape[-1], p[b + "q"].shape[0]
        d = c // self.agg_heads
        k, v = mx.split(mx.addmm(p[b + "kv.bias"], x, p[b + "kv.weight"]), 2, axis=-1)
        k, v = (t.reshape(n, -1, self.agg_heads, d).transpose(0, 2, 1, 3) for t in (k, v))
        q = mx.broadcast_to(
            p[b + "q"].reshape(1, nq, self.agg_heads, d).transpose(0, 2, 1, 3), (n, self.agg_heads, nq, d)
        )
        o = mx.fast.scaled_dot_product_attention(q.astype(dt), k, v, scale=d**-0.5)
        o = mx.addmm(p[b + "out.bias"], o.transpose(0, 2, 1, 3).reshape(n, nq, c), p[b + "out.weight"])
        return auto_layer_norm(o, p[b + "norm_out.weight"], p[b + "norm_out.bias"], LN_EPS), x

    def forward(self, x: mx.array) -> mx.array:
        """Normalised `[B, 3, H, W]` -> L2-normalised descriptors `[B, dim]` (float32)."""
        p = self.p
        n, h, w = x.shape[0], x.shape[2] // PATCH, x.shape[3] // PATCH
        f = self.trunk.tokens(x, norm=False)[:, 1:].reshape(n, h, w, -1)
        f = mx.conv2d(f, p["agg.proj.weight"], padding=1) + p["agg.proj.bias"]
        f = auto_layer_norm(f.reshape(n, h * w, -1), p["agg.norm.weight"], p["agg.norm.bias"], LN_EPS)
        outs = []
        for i in range(self.agg_depth):
            o, f = self._block(i, f)
            outs.append(o)
        o = mx.concatenate(outs, axis=1).transpose(0, 2, 1)  # [B, C, depth * Q]
        y = (o.astype(mx.float32) @ p["fc.weight"].astype(mx.float32) + p["fc.bias"].astype(mx.float32)).reshape(n, -1)
        return y * mx.rsqrt(mx.maximum(mx.sum(y * y, axis=-1, keepdims=True), 1e-24))

    def __call__(self, x: mx.array) -> np.ndarray:
        """Normalised `[B, 3, H, W]` -> float32 descriptors `[B, dim]` on the host."""
        return to_host(self.forward(x))
