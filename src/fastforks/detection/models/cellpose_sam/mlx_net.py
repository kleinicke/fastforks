"""Cellpose-SAM tile network on Apple MLX (`device="mlx"`): `net.CellposeSAM`, hand-written.

Prepared once, at conversion (stored float32, cast to the run dtype by the cache):
- the 8 x 8 patch convolution as one matmul on `(y, x, c)`-flattened patches, the position table `[1024, C]`;
- q / k / v as one `[C, 3 C]` matmul (the checkpoint's `qkv`), the relative-position tables resized and gathered
  (`net.rel_pos`) to `[32, 32, 64]` for height and width, per block;
- the neck's 1 x 1 convolution as a matmul, its 3 x 3 convolution as an NHWC kernel, the 1 x 1 output convolution.

Attention is `net`'s `augmented` form: the bias `rel_h[q, kh] + rel_w[q, kw]` folded into one dot product of head dim
`64 + 32 + 32 = 128` (`q' = [q / 8, q Rh, q Rw]`, `k' = [k, one-hot(kh), one-hot(kw)]`, values zero-padded), which
MLX runs fused, so the 1024 x 1024 score matrix is never materialised. The residual stream, LayerNorm statistics and
GELU are as the shared ViT blocks (`mlx_vit`); the two neck LayerNorms and the flows leave in float32.

The call takes normalised tiles `[B, 3, 256, 256]` and returns float32 `[B, 3, 256, 256]` (`dy`, `dx`, logit).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.mlx import converted, mx, to_mx
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared.mlx_vit import gelu

from .net import DEPTH, HEADS, NECK, NOUT, PATCH, TILE, TOKENS

if TYPE_CHECKING:
    import torch

    from fastforks.detection._runner import Context

LAYOUT = "v1"  # version of `prepare`'s parameter layout (part of the conversion cache's file name)
EPS = 1e-6
DIM = 1024


def _rel(table: np.ndarray, side: int) -> np.ndarray:
    """`net.rel_pos` in numpy: `[L, d]` resized to `2 side - 1` (linear, `align_corners=False`) -> `[side, side, d]`."""
    n, length = 2 * side - 1, table.shape[0]
    if length != n:
        src = np.maximum((np.arange(n) + 0.5) * length / n - 0.5, 0.0)
        lo = np.minimum(np.floor(src).astype(np.int64), length - 1)
        hi = np.minimum(lo + 1, length - 1)
        frac = (src - lo)[:, None]
        table = table[lo] * (1 - frac) + table[hi] * frac
    idx = np.arange(side)[:, None] - np.arange(side)[None, :] + side - 1
    return table[idx]


def prepare(state: dict[str, torch.Tensor]) -> dict[str, mx.array]:
    """The checkpoint (torch tensors) -> the float32 arrays the forward uses. Empties `state`."""
    out: dict[str, mx.array] = {}

    def take(k: str) -> np.ndarray:
        return state.pop(k).double().numpy()

    def put(k: str, v: np.ndarray) -> None:
        out[k] = mx.array(np.ascontiguousarray(v, dtype=np.float32))

    e = "encoder."
    put("patch.weight", take(f"{e}patch_embed.proj.weight").transpose(2, 3, 1, 0).reshape(-1, DIM))  # (y, x, c) -> C
    put("patch.bias", take(f"{e}patch_embed.proj.bias"))
    put("pos", take(f"{e}pos_embed").reshape(-1, DIM))
    for i in range(DEPTH):
        b, s = f"blocks.{i}.", f"{e}blocks.{i}."
        for n in ("norm1", "norm2"):
            put(f"{b}{n}.weight", take(f"{s}{n}.weight"))
            put(f"{b}{n}.bias", take(f"{s}{n}.bias"))
        for n, src in (("qkv", "attn.qkv"), ("proj", "attn.proj"), ("fc1", "mlp.lin1"), ("fc2", "mlp.lin2")):
            put(f"{b}{n}.weight", take(f"{s}{src}.weight").T)
            put(f"{b}{n}.bias", take(f"{s}{src}.bias"))
        put(f"{b}rel_h", _rel(take(f"{s}attn.rel_pos_h"), TOKENS))
        put(f"{b}rel_w", _rel(take(f"{s}attn.rel_pos_w"), TOKENS))
    n = f"{e}neck."
    put("neck.conv1", take(f"{n}0.weight").reshape(NECK, DIM).T)
    put("neck.ln1.weight", take(f"{n}1.weight"))
    put("neck.ln1.bias", take(f"{n}1.bias"))
    put("neck.conv2", take(f"{n}2.weight").transpose(0, 2, 3, 1))  # [O, kh, kw, I]
    put("neck.ln2.weight", take(f"{n}3.weight"))
    put("neck.ln2.bias", take(f"{n}3.bias"))
    put("out.weight", take("out.weight").reshape(NOUT * PATCH**2, NECK).T)
    put("out.bias", take("out.bias"))
    return out


def fp32(name: str) -> bool:
    """Whether the parameter `name` stays float32 in a float16 run."""
    return name.startswith(("neck.ln", "out."))


def _block(p: dict[str, mx.array], i: int, x: mx.array) -> mx.array:
    """Global-attention block `i` on tokens `[B, 1024, C]`."""
    b = f"blocks.{i}."
    n, d = x.shape[0], DIM // HEADS
    dt = p[b + "qkv.weight"].dtype
    h = auto_layer_norm(x, p[b + "norm1.weight"], p[b + "norm1.bias"], EPS).astype(dt)
    qkv = mx.split(mx.addmm(p[b + "qkv.bias"], h, p[b + "qkv.weight"]), 3, -1)
    q, k, v = (a.reshape(n, TOKENS, TOKENS, HEADS, d) for a in qkv)
    rel_h = mx.einsum("bhwnc,hkc->bnhwk", q, p[b + "rel_h"]).reshape(n, HEADS, TOKENS * TOKENS, TOKENS)
    rel_w = mx.einsum("bhwnc,wkc->bnhwk", q, p[b + "rel_w"]).reshape(n, HEADS, TOKENS * TOKENS, TOKENS)
    qt, kt, vt = (a.reshape(n, TOKENS * TOKENS, HEADS, d).transpose(0, 2, 1, 3) for a in (q, k, v))
    onehot = p["onehot"]  # [1024, 64]
    qa = mx.concatenate([qt * d**-0.5, rel_h, rel_w], -1)
    ka = mx.concatenate([kt, mx.broadcast_to(onehot.astype(dt), (n, HEADS, *onehot.shape))], -1)
    va = mx.concatenate([vt, mx.zeros((n, HEADS, TOKENS * TOKENS, 2 * TOKENS), dt)], -1)
    o = mx.fast.scaled_dot_product_attention(qa, ka, va, scale=1.0)[..., :d]
    o = o.transpose(0, 2, 1, 3).reshape(n, TOKENS * TOKENS, DIM)
    x = x + mx.addmm(p[b + "proj.bias"], o, p[b + "proj.weight"])
    h = auto_layer_norm(x, p[b + "norm2.weight"], p[b + "norm2.bias"], EPS).astype(dt)
    h = gelu(mx.addmm(p[b + "fc1.bias"], h, p[b + "fc1.weight"]))
    return x + mx.addmm(p[b + "fc2.bias"], h, p[b + "fc2.weight"])


def forward(p: dict[str, mx.array], x: mx.array) -> mx.array:
    """Normalised tiles `[B, 3, 256, 256]` -> float32 `[B, 3, 256, 256]`."""
    n = x.shape[0]
    x = x.astype(p["patch.weight"].dtype).reshape(n, 3, TOKENS, PATCH, TOKENS, PATCH)
    x = x.transpose(0, 2, 4, 3, 5, 1).reshape(n, TOKENS * TOKENS, -1)  # patches, (y, x, c) within
    t = mx.addmm(p["patch.bias"], x, p["patch.weight"]) + p["pos"]
    prev = None
    for i in range(DEPTH):
        t = _block(p, i, t)
        mx.async_eval(t)
        if prev is not None:
            mx.eval(prev)
        prev = t
    y = (t @ p["neck.conv1"]).astype(mx.float32)
    y = auto_layer_norm(y, p["neck.ln1.weight"], p["neck.ln1.bias"], EPS)
    y = mx.conv2d(y.reshape(n, TOKENS, TOKENS, NECK).astype(p["neck.conv2"].dtype), p["neck.conv2"], padding=1)
    y = auto_layer_norm(y.astype(mx.float32), p["neck.ln2.weight"], p["neck.ln2.bias"], EPS)
    y = mx.addmm(p["out.bias"], y.astype(p["out.weight"].dtype), p["out.weight"])  # [B, 32, 32, 3 * 64]
    y = y.reshape(n, TOKENS, TOKENS, NOUT, PATCH, PATCH).transpose(0, 3, 1, 4, 2, 5)  # pixel shuffle
    return y.reshape(n, NOUT, TILE, TILE).astype(mx.float32)


class Engine:
    """The MLX network of one loaded model: converted weights and the tile forward."""

    def __init__(self, ctx: Context) -> None:
        """Convert (or read the cached) weights for `ctx`."""
        self.p = converted(ctx, LAYOUT, lambda: prepare(dict(ctx.state_dict())), dtype=ctx.dtype, fp32=fp32)
        eye = np.eye(TOKENS, dtype=np.float32)  # key (kh, kw): a 1 in columns kh and TOKENS + kw
        self.p["onehot"] = mx.array(np.concatenate([np.repeat(eye, TOKENS, 0), np.tile(eye, (TOKENS, 1))], 1))

    def __call__(self, tiles: torch.Tensor) -> torch.Tensor:
        """Normalised `[B, 3, 256, 256]` CPU tiles -> float32 CPU flows `[B, 3, 256, 256]`."""
        import torch  # noqa: PLC0415 - the runner's tiling and masks are torch

        out = forward(self.p, to_mx(tiles.contiguous()))
        mx.eval(out)
        return torch.from_numpy(np.array(out))
