"""PARSeq on Apple MLX, written in `mlx.core` operations.

The ViT encoder (`shared.mlx_vit` blocks over a patch-embedding matmul) and the one-layer decoder run as upstream's
greedy autoregressive loop with a key / value cache: the content stream of a token does not depend on the other tokens,
so each step adds one row to the self-attention's keys and values (no mask: a query sees every content row up to it),
and the encoder memory's cross-attention keys and values are projected once. The refinement pass runs all 26 queries
with the cloze mask and the padding after the first end token.

Weights are converted once (`prepare`, float64 on the host) into the run dtype and read back from the conversion cache.
Logits are float32.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core import mlx as mlx_core
from fastforks._core.mlx import mx
from fastforks._core.np_checkpoint import f64
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared import mlx_vit

if TYPE_CHECKING:
    from collections.abc import Mapping

    import torch

__all__ = ["SOURCES", "MlxParseq", "prepare"]

SOURCES = (Path(__file__), Path(mlx_vit.__file__))
PATCH = (4, 8)
IMAGE = (32, 128)
STEPS = 26
EOS = 0


def prepare(state: Mapping[str, torch.Tensor], dim: int) -> dict[str, mx.array]:
    """The checkpoint -> float32 host arrays of this layout (`[in, out]` matrices, the MHA projections split)."""

    def take(k: str) -> np.ndarray:
        return f64(state[k])

    out: dict[str, np.ndarray] = {}
    enc = {k[len("encoder.") :]: v for k, v in state.items() if k.startswith("encoder.blocks.")}
    for k, v in mlx_vit.transformer_params(dict(enc)).items():  # float32 arrays; stored below through the cache
        out[f"enc.{k}"] = np.array(v)
    w = take("encoder.patch_embed.proj.weight")  # [O, C, kh, kw] -> [kh * kw * C, O]
    out["enc.patch.weight"] = w.transpose(2, 3, 1, 0).reshape(-1, w.shape[0])
    out["enc.patch.bias"] = take("encoder.patch_embed.proj.bias")
    out["enc.pos"] = take("encoder.pos_embed")[0]
    out["enc.norm.weight"] = take("encoder.norm.weight")
    out["enc.norm.bias"] = take("encoder.norm.bias")
    for ln in ("norm1", "norm2", "norm_q", "norm_c"):
        out[f"dec.{ln}.weight"] = take(f"decoder.layers.0.{ln}.weight")
        out[f"dec.{ln}.bias"] = take(f"decoder.layers.0.{ln}.bias")
    out["dec.norm.weight"], out["dec.norm.bias"] = take("decoder.norm.weight"), take("decoder.norm.bias")
    for att, name in (("self_attn", "sa"), ("cross_attn", "ca")):
        wq, wk, wv = np.split(take(f"decoder.layers.0.{att}.in_proj_weight"), 3)
        bq, bk, bv = np.split(take(f"decoder.layers.0.{att}.in_proj_bias"), 3)
        out[f"dec.{name}.q.weight"], out[f"dec.{name}.q.bias"] = wq.T, bq
        out[f"dec.{name}.kv.weight"], out[f"dec.{name}.kv.bias"] = np.concatenate([wk, wv]).T, np.concatenate([bk, bv])
        out[f"dec.{name}.o.weight"] = take(f"decoder.layers.0.{att}.out_proj.weight").T
        out[f"dec.{name}.o.bias"] = take(f"decoder.layers.0.{att}.out_proj.bias")
    for n in ("linear1", "linear2"):
        out[f"dec.{n}.weight"] = take(f"decoder.layers.0.{n}.weight").T
        out[f"dec.{n}.bias"] = take(f"decoder.layers.0.{n}.bias")
    out["head.weight"], out["head.bias"] = take("head.weight").T, take("head.bias")
    out["embed"] = take("text_embed.embedding.weight") * math.sqrt(dim)
    out["pos_queries"] = take("pos_queries")[0]
    return {k: mx.array(np.ascontiguousarray(v, dtype=np.float32)) for k, v in out.items()}


def _attend(q: mx.array, k: mx.array, v: mx.array, heads: int, mask: mx.array | None = None) -> mx.array:
    """`q` `[B, Lq, C]`, `k`, `v` `[B, Lk, C]` -> `[B, Lq, C]`."""
    b, lq, c = q.shape
    d = c // heads

    def split(t: mx.array) -> mx.array:
        return t.reshape(b, -1, heads, d).transpose(0, 2, 1, 3)

    out = mlx_core.attention(split(q), split(k), split(v), scale=d**-0.5, mask=mask)
    return out.transpose(0, 2, 1, 3).reshape(b, lq, c)


class MlxParseq:
    """The network on arrays from `prepare` (run dtype): `__call__` takes `[B, 3, 32, 128]` -> logits `[B, 26, 95]`."""

    def __init__(self, arrays: Mapping[str, mx.array], dim: int, enc_heads: int, dec_heads: int) -> None:
        """Hold the arrays (as read from the cache) and the head counts."""
        self.a = dict(arrays)
        self.dim, self.enc_heads, self.dec_heads = dim, enc_heads, dec_heads
        self.enc = {k[4:]: v for k, v in self.a.items() if k.startswith("enc.blocks.")}
        self.depth = mlx_vit.depth_of(self.enc)
        self._compiled = mx.compile(self._forward)

    def _lin(self, x: mx.array, name: str) -> mx.array:
        return mx.addmm(self.a[f"{name}.bias"], x, self.a[f"{name}.weight"])

    def _ln(self, x: mx.array, name: str, eps: float) -> mx.array:
        return auto_layer_norm(x, self.a[f"{name}.weight"], self.a[f"{name}.bias"], eps).astype(
            self.a["head.weight"].dtype
        )

    def encode(self, x: mx.array) -> mx.array:
        """Memory tokens `[B, 128, dim]` of `[B, 3, 32, 128]`."""
        b, c = x.shape[:2]
        (h0, w0), (ph, pw) = (IMAGE[0] // PATCH[0], IMAGE[1] // PATCH[1]), PATCH
        t = x.reshape(b, c, h0, ph, w0, pw).transpose(0, 2, 4, 3, 5, 1).reshape(b, h0 * w0, ph * pw * c)
        t = mx.addmm(self.a["enc.patch.bias"], t.astype(self.a["enc.patch.weight"].dtype), self.a["enc.patch.weight"])
        t = t + self.a["enc.pos"]
        for i in range(self.depth):
            t = mlx_vit.block(self.enc, i, t, self.enc_heads, 1e-6)
        return auto_layer_norm(t, self.a["enc.norm.weight"], self.a["enc.norm.bias"], 1e-6)

    def _layer(self, q: mx.array, kv_self: mx.array, kv_mem: mx.array, mask: mx.array | None) -> mx.array:
        """The decoder layer and head on queries `q` `[B, L, C]` over the packed self and memory keys / values."""
        a, heads = self.a, self.dec_heads
        h = self._lin(self._ln(q, "dec.norm_q", 1e-5), "dec.sa.q")
        k, v = mx.split(kv_self, 2, axis=-1)
        x = q + self._lin(_attend(h, k, v, heads, mask), "dec.sa.o")
        h = self._lin(self._ln(x, "dec.norm1", 1e-5), "dec.ca.q")
        k, v = mx.split(kv_mem, 2, axis=-1)
        x = x + self._lin(_attend(h, k, v, heads), "dec.ca.o")
        h = mlx_vit.gelu(self._lin(self._ln(x, "dec.norm2", 1e-5), "dec.linear1"))
        x = x + self._lin(h, "dec.linear2")
        x = auto_layer_norm(x, a["dec.norm.weight"], a["dec.norm.bias"], 1e-5)
        return self._lin(x, "head").astype(mx.float32)

    def _content_kv(self, content: mx.array) -> mx.array:
        return self._lin(self._ln(content, "dec.norm_c", 1e-5), "dec.sa.kv")

    def __call__(self, x: mx.array) -> mx.array:
        """Logits of `x` `[B, 3, 32, 128]`: the whole decoding is one compiled graph (26 launch-bound steps)."""
        return self._compiled(x)

    def _forward(self, x: mx.array, refine_iters: int = 1) -> mx.array:
        """Greedy decoding of all 26 steps, then `refine_iters` cloze passes (no early exit)."""
        a = self.a
        b = x.shape[0]
        dt = a["head.weight"].dtype
        memory = self.encode(x.astype(dt))
        kv_mem = self._lin(memory, "dec.ca.kv")
        queries = mx.broadcast_to(a["pos_queries"][None], (b, STEPS, self.dim))
        bos = a["embed"].shape[0] - 2  # token ids: 0 end, 1..94 charset, 95 begin, 96 padding
        ids = mx.full((b,), bos, dtype=mx.int32)
        kvs, logits = [], []
        for i in range(STEPS):
            content = a["embed"][ids][:, None]
            if i > 0:
                content = content + a["pos_queries"][i - 1]
            kvs.append(self._content_kv(content))
            logit = self._layer(queries[:, i : i + 1], mx.concatenate(kvs, axis=1), kv_mem, None)
            logits.append(logit)
            ids = mx.argmax(logit[:, 0], axis=-1).astype(mx.int32)
        out = mx.concatenate(logits, axis=1)
        for _ in range(refine_iters):
            ids_in = mx.concatenate(
                [mx.full((b, 1), bos, dtype=mx.int32), mx.argmax(out[:, :-1], axis=-1).astype(mx.int32)], 1
            )
            padding = mx.cumsum((ids_in == EOS).astype(mx.int32), axis=-1) > 0
            content = a["embed"][ids_in]
            content = mx.concatenate([content[:, :1], content[:, 1:] + a["pos_queries"][: STEPS - 1]], axis=1)
            idx = mx.arange(STEPS)
            cloze = idx[None, :] == idx[:, None] + 1  # key j = i + 1 is masked for query i
            allowed = ~(cloze[None] | padding[:, None, :])  # [B, 26, 26]
            out = self._layer(queries, self._content_kv(content), kv_mem, allowed[:, None])
        return out
