"""Florence-2 written in MLX operations: the DaViT image tower and projector, the BART encoder and a cached decoder.

The checkpoint's tensors are read as NumPy arrays (no torch), converted once into this module's layout (`convert`:
convolutions NHWC, linear weights `[in, out]`, the self-attention q/k/v and the cross-attention k/v packed) and kept in
the run dtype by `fastforks._core.mlx.convert_cached`. Compute follows transformers' `modeling_florence2` and
`modeling_bart` (post-norm layers, learned positions with offset 2, no embedding scale, tied output embedding):

- `vision`: `[1, 768, 768, 3]` normalised pixels -> `[1, 577, 768]` image tokens (the mean token first, then the 24 x 24
  map). The depthwise convolutions are MLX's grouped convolution; window attention is `attention` over 12 x 12
  windows; channel attention's `[d, d]` score matrix (a sum over every pixel) is float32.
- `Encoder`: the prompt's embeddings joined to the image tokens through the bidirectional BART encoder.
- `Decoder`: one token per call for each beam; self-attention keys and values are cached (`Cache`, re-ordered by the
  beam search), the cross-attention ones are computed once per prompt and shared by every beam.

Logits come back float32 in every run dtype.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import attention, convert_cached, mx
from fastforks.shared.mlx_vit import gelu

if TYPE_CHECKING:
    from fastforks._core.runner import Context

__all__ = ["LAYOUT", "SOURCES", "Decoder", "Encoder", "Vision", "convert", "load"]

LAYOUT = "florence2-v1"
SOURCES = (Path(__file__),)
_EPS = 1e-5
_WINDOW = 12
_TEXT = "model.language_model."
_TOWER = "model.vision_tower."
_PROJ = "model.multi_modal_projector."
_NO_TRANSPOSE = ("embed_positions", "shared", "row_embeddings", "column_embeddings", "pos_idx_to_embed")


def _weights_index(ctx: Context) -> int:
    return next(i for i, w in enumerate(ctx.variant.weights) if w.name.endswith(".safetensors"))


def _config(ctx: Context) -> dict[str, Any]:
    import json  # noqa: PLC0415 - a cache miss only

    index = next(i for i, w in enumerate(ctx.variant.weights) if w.name.endswith(".config.json"))
    return json.loads(ctx.weights()[index].read_text())


def convert(ctx: Context) -> tuple[dict[str, mx.array], dict[str, Any]]:
    """The checkpoint's tensors in this module's layout (float32 here; `convert_cached` casts), and the config."""
    cfg = _config(ctx)
    state = ctx.state_arrays(_weights_index(ctx), key=None, strip="")
    out: dict[str, np.ndarray] = {}
    for key, tensor in state.items():
        a = np.asarray(tensor, np.float32)
        if a.ndim == 4:  # noqa: PLR2004 - a convolution: [O, I, kh, kw] -> [O, kh, kw, I]
            out[key] = np.ascontiguousarray(a.transpose(0, 2, 3, 1))
        elif a.ndim == 2 and not any(n in key for n in _NO_TRANSPOSE):  # noqa: PLR2004 - a linear: [out, in] -> [in, out]
            out[key] = np.ascontiguousarray(a.T)
        else:
            out[key] = np.ascontiguousarray(a)
    out.pop(_PROJ + "visual_temporal_embed.pos_idx_to_embed", None)  # only row 0 is used: re-added below
    out[_PROJ + "temporal"] = np.ascontiguousarray(
        state[_PROJ + "visual_temporal_embed.pos_idx_to_embed"][:1], np.float32
    )
    for stack in ("encoder", "decoder"):  # q, k, v of a self-attention (k, v of a cross-attention) in one matmul
        for i in range(cfg["text_config"][f"{stack}_layers"]):
            base = f"{_TEXT}{stack}.layers.{i}."
            names = ["self_attn"] + (["encoder_attn"] if stack == "decoder" else [])
            for at in names:
                parts = ("q_proj", "k_proj", "v_proj") if at == "self_attn" else ("k_proj", "v_proj")
                fused = "qkv" if at == "self_attn" else "kv"
                for kind in ("weight", "bias"):
                    pieces = [out.pop(f"{base}{at}.{p}.{kind}") for p in parts]
                    out[f"{base}{at}.{fused}.{kind}"] = np.ascontiguousarray(np.concatenate(pieces, axis=-1))
    arrays = {k: mx.array(v) for k, v in out.items()}
    return arrays, {"text": cfg["text_config"], "vision": cfg["vision_config"]}


def load(ctx: Context) -> tuple[dict[str, mx.array], dict[str, Any]]:
    """The converted arrays from the conversion cache (converted on a miss) and the checkpoint's configuration."""
    found = convert_cached(
        ctx, LAYOUT, lambda: convert(ctx), dtype=ctx.dtype, weights=_weights_index(ctx), sources=SOURCES
    )
    mx.eval(list(found.arrays.values()))
    return found.arrays, found.config


def _layer_norm(x: mx.array, w: dict[str, mx.array], prefix: str) -> mx.array:
    return mx.fast.layer_norm(x, w[prefix + "weight"], w[prefix + "bias"], _EPS)


def _linear(x: mx.array, w: dict[str, mx.array], prefix: str) -> mx.array:
    bias = w.get(prefix + "bias")
    return x @ w[prefix + "weight"] if bias is None else mx.addmm(bias, x, w[prefix + "weight"])


def _depthwise(x: mx.array, w: dict[str, mx.array], prefix: str) -> mx.array:
    """`conv(x) + x` with the 3 x 3 depthwise convolution (NHWC)."""
    return x + mx.conv2d(x, w[prefix + "weight"], padding=1, groups=x.shape[-1]) + w[prefix + "bias"]


def _ffn(x: mx.array, w: dict[str, mx.array], prefix: str) -> mx.array:
    return _linear(gelu(_linear(x, w, prefix + "fc1.")), w, prefix + "fc2.")


class Vision:
    """The DaViT tower and `Florence2MultiModalProjector`."""

    def __init__(self, w: dict[str, mx.array], cfg: dict[str, Any]) -> None:
        """Keep the tower's arrays and structure."""
        self.w = w
        self.depths = cfg["depths"]
        self.heads = cfg["num_heads"]
        self.groups = cfg["num_groups"]
        self.prenorm = cfg["patch_prenorm"]
        self.stride = cfg["patch_stride"]
        self.padding = cfg["patch_padding"]

    def window_attention(self, x: mx.array, prefix: str, heads: int) -> mx.array:
        """Self-attention inside 12 x 12 windows of `[B, H, W, C]` (zero-padded to whole windows)."""
        b, h, wd, c = x.shape
        ph, pw = -h % _WINDOW, -wd % _WINDOW
        if ph or pw:
            x = mx.pad(x, [(0, 0), (0, ph), (0, pw), (0, 0)])
        hp, wp = h + ph, wd + pw
        x = x.reshape(b, hp // _WINDOW, _WINDOW, wp // _WINDOW, _WINDOW, c).transpose(0, 1, 3, 2, 4, 5)
        x = x.reshape(-1, _WINDOW * _WINDOW, c)
        n = x.shape[0]
        qkv = _linear(x, self.w, prefix + "qkv.").reshape(n, _WINDOW * _WINDOW, 3, heads, c // heads)
        q, k, v = (qkv[:, :, i].transpose(0, 2, 1, 3) for i in range(3))
        y = attention(q, k, v, scale=(c // heads) ** -0.5)
        y = _linear(y.transpose(0, 2, 1, 3).reshape(n, _WINDOW * _WINDOW, c), self.w, prefix + "proj.")
        y = y.reshape(b, hp // _WINDOW, wp // _WINDOW, _WINDOW, _WINDOW, c).transpose(0, 1, 3, 2, 4, 5)
        return y.reshape(b, hp, wp, c)[:, :h, :wd]

    def channel_attention(self, x: mx.array, prefix: str, groups: int) -> mx.array:
        """Attention between the channels of each group, `softmax(q k^T / sqrt(N)) v`, over `[B, N, C]` tokens."""
        b, n, c = x.shape
        qkv = _linear(x, self.w, prefix + "qkv.").reshape(b, n, 3, groups, c // groups)
        q, k, v = (qkv[:, :, i].transpose(0, 2, 3, 1) for i in range(3))  # [B, groups, d, N]
        # in float32: the score is a sum over every pixel (36864 in the first stage)
        scores = (q.astype(mx.float32) * np.float32(n**-0.5)) @ k.astype(mx.float32).swapaxes(-1, -2)
        attn = mx.softmax(scores, axis=-1).astype(q.dtype)
        y = (attn @ v).transpose(0, 3, 1, 2).reshape(b, n, c)
        return _linear(y, self.w, prefix + "proj.")

    def spatial_block(self, x: mx.array, prefix: str, heads: int) -> mx.array:
        """Depthwise conv, window attention, depthwise conv, MLP (each with its residual)."""
        b, h, wd, c = x.shape
        x = _depthwise(x, self.w, prefix + "conv1.")
        y = _layer_norm(x.reshape(b, h * wd, c), self.w, prefix + "norm1.").reshape(b, h, wd, c)
        x = x + self.window_attention(y, prefix + "window_attn.", heads)
        x = _depthwise(x, self.w, prefix + "conv2.").reshape(b, h * wd, c)
        x = x + _ffn(_layer_norm(x, self.w, prefix + "norm2."), self.w, prefix + "ffn.")
        return x.reshape(b, h, wd, c)

    def channel_block(self, x: mx.array, prefix: str, groups: int) -> mx.array:
        """Depthwise conv, channel attention, depthwise conv, MLP (each with its residual)."""
        b, h, wd, c = x.shape
        x = _depthwise(x, self.w, prefix + "conv1.").reshape(b, h * wd, c)
        x = x + self.channel_attention(_layer_norm(x, self.w, prefix + "norm1."), prefix + "channel_attn.", groups)
        x = _depthwise(x.reshape(b, h, wd, c), self.w, prefix + "conv2.").reshape(b, h * wd, c)
        x = x + _ffn(_layer_norm(x, self.w, prefix + "norm2."), self.w, prefix + "ffn.")
        return x.reshape(b, h, wd, c)

    def tower(self, x: mx.array) -> mx.array:
        """`[B, H, W, 3]` -> the last stage's `[B, H / 32, W / 32, 1024]` map."""
        for stage, depth in enumerate(self.depths):
            prefix = f"{_TOWER}convs.{stage}."
            if self.prenorm[stage]:
                x = _layer_norm(x, self.w, prefix + "norm.")
            pad = self.padding[stage]
            x = mx.conv2d(x, self.w[prefix + "conv.weight"], stride=self.stride[stage], padding=pad)
            x = x + self.w[prefix + "conv.bias"]
            if not self.prenorm[stage]:
                x = _layer_norm(x, self.w, prefix + "norm.")
            for i in range(depth):
                base = f"{_TOWER}blocks.{stage}.{i}."
                x = self.spatial_block(x, base + "spatial_block.", self.heads[stage])
                x = self.channel_block(x, base + "channel_block.", self.groups[stage])
        return x

    def project(self, x: mx.array) -> mx.array:
        """The map -> `[B, 1 + H * W, 768]` tokens: mean token first, positions added, projected and normalised."""
        b, h, wd, c = x.shape
        cols = self.w[_PROJ + "image_position_embed.column_embeddings.weight"][:wd]
        rows = self.w[_PROJ + "image_position_embed.row_embeddings.weight"][:h]
        pos = mx.concatenate(
            [
                mx.broadcast_to(cols[None], (h, wd, cols.shape[-1])),
                mx.broadcast_to(rows[:, None], (h, wd, rows.shape[-1])),
            ],
            axis=-1,
        )
        tokens = (x + pos).reshape(b, h * wd, c) + self.w[_PROJ + "temporal"].reshape(1, 1, c)
        mean = mx.mean(tokens.astype(mx.float32), axis=1, keepdims=True).astype(tokens.dtype)
        tokens = mx.concatenate([mean, tokens], axis=1) @ self.w[_PROJ + "image_projection.weight"]
        return _layer_norm(tokens, self.w, _PROJ + "image_proj_norm.")

    def __call__(self, pixels: mx.array) -> mx.array:
        """`[B, H, W, 3]` normalised pixels -> image tokens."""
        return self.project(self.tower(pixels))


def _heads(x: mx.array, heads: int) -> mx.array:
    b, n, c = x.shape
    return x.reshape(b, n, heads, c // heads).transpose(0, 2, 1, 3)


def _merge(x: mx.array) -> mx.array:
    b, h, n, d = x.shape
    return x.transpose(0, 2, 1, 3).reshape(b, n, h * d)


class Encoder:
    """Embeddings of the prompt joined to the image tokens, through the bidirectional BART encoder."""

    def __init__(self, w: dict[str, mx.array], cfg: dict[str, Any]) -> None:
        """Keep the encoder's arrays and structure."""
        self.w = w
        self.layers = cfg["encoder_layers"]
        self.heads = cfg["encoder_attention_heads"]

    def embed(self, ids: mx.array) -> mx.array:
        """The shared token embedding of `[B, N]` ids."""
        return self.w[_TEXT + "shared.weight"][ids]

    def __call__(self, features: mx.array, ids: mx.array) -> mx.array:
        """`[B, 577, 768]` image tokens and `[B, M]` prompt ids -> `[B, 577 + M, 768]` hidden states."""
        w = self.w
        x = mx.concatenate([features, self.embed(ids)], axis=1)
        x = x + w[_TEXT + "encoder.embed_positions.weight"][2 : 2 + x.shape[1]]
        x = _layer_norm(x, w, _TEXT + "encoder.layernorm_embedding.")
        for i in range(self.layers):
            p = f"{_TEXT}encoder.layers.{i}."
            c = x.shape[-1]
            q, k, v = (_heads(t, self.heads) for t in mx.split(_linear(x, w, p + "self_attn.qkv."), 3, axis=-1))
            y = _linear(_merge(attention(q, k, v, scale=(c // self.heads) ** -0.5)), w, p + "self_attn.out_proj.")
            x = _layer_norm(x + y, w, p + "self_attn_layer_norm.")
            x = _layer_norm(x + _ffn(x, w, p), w, p + "final_layer_norm.")
        return x


@dataclass
class Cache:
    """The decoder's self-attention keys and values, one `[beams, heads, tokens, d]` pair per layer, and its length."""

    keys: list[mx.array | None]
    values: list[mx.array | None]
    length: int = 0

    def reorder(self, index: mx.array) -> None:
        """Keep the beams `index` (in that order)."""
        self.keys = [None if k is None else k[index] for k in self.keys]
        self.values = [None if v is None else v[index] for v in self.values]


class Decoder:
    """The BART decoder with a key / value cache; the output embedding is the (tied) token embedding."""

    def __init__(self, w: dict[str, mx.array], cfg: dict[str, Any]) -> None:
        """Keep the decoder's arrays and structure."""
        self.w = w
        self.layers = cfg["decoder_layers"]
        self.heads = cfg["decoder_attention_heads"]

    def new_cache(self) -> Cache:
        """An empty cache."""
        return Cache([None] * self.layers, [None] * self.layers)

    def cross(self, encoded: mx.array) -> list[tuple[mx.array, mx.array]]:
        """Each layer's cross-attention keys and values `[1, heads, S, d]` of the encoder output, for all beams."""
        out = []
        for i in range(self.layers):
            kv = _linear(encoded, self.w, f"{_TEXT}decoder.layers.{i}.encoder_attn.kv.")
            k, v = mx.split(kv, 2, axis=-1)
            out.append((_heads(k, self.heads), _heads(v, self.heads)))
        return out

    def __call__(self, tokens: mx.array, cache: Cache, cross: list[tuple[mx.array, mx.array]]) -> mx.array:
        """The next token of every beam: `[B]` ids at position `cache.length` -> float32 logits `[B, vocab]`."""
        w = self.w
        b = tokens.shape[0]
        x = w[_TEXT + "shared.weight"][tokens][:, None] + w[_TEXT + "decoder.embed_positions.weight"][cache.length + 2]
        x = _layer_norm(x, w, _TEXT + "decoder.layernorm_embedding.")
        c = x.shape[-1]
        scale = (c // self.heads) ** -0.5
        for i in range(self.layers):
            p = f"{_TEXT}decoder.layers.{i}."
            q, k, v = (_heads(t, self.heads) for t in mx.split(_linear(x, w, p + "self_attn.qkv."), 3, axis=-1))
            old_k, old_v = cache.keys[i], cache.values[i]
            if old_k is not None:
                k, v = mx.concatenate([old_k, k], axis=2), mx.concatenate([old_v, v], axis=2)
            cache.keys[i], cache.values[i] = k, v
            y = _linear(_merge(attention(q, k, v, scale=scale)), w, p + "self_attn.out_proj.")
            x = _layer_norm(x + y, w, p + "self_attn_layer_norm.")
            # the beams are queries of one sequence of keys: no copy of the encoder's keys per beam
            q = _heads(_linear(x, w, p + "encoder_attn.q_proj."), self.heads).transpose(2, 1, 0, 3)  # [1, heads, B, d]
            y = attention(q, cross[i][0], cross[i][1], scale=scale).transpose(2, 1, 0, 3)  # [B, heads, 1, d]
            y = _linear(_merge(y), w, p + "encoder_attn.out_proj.")
            x = _layer_norm(x + y, w, p + "encoder_attn_layer_norm.")
            x = _layer_norm(x + _ffn(x, w, p), w, p + "final_layer_norm.")
        cache.length += 1
        return (x[:, 0] @ w[_TEXT + "shared.weight"].T).astype(mx.float32).reshape(b, -1)
