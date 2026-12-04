"""CLIPSeg on Apple MLX, hand-written: the CLIP ViT-B/16 vision tower, the CLIP text tower and the FiLM decoder.

The maths of transformers' `CLIPSegForImageSegmentation` (checkpoint `CIDAS/clipseg-rd64-refined`), in the run dtype:

- vision (`MlxClipSeg.encode`): the 16 x 16 patch embedding as one matmul on `mlx_vit.patches`, the class token, the
  position table already resized to the 22 x 22 grid of the 352 x 352 input (bicubic, once, in the conversion), the
  pre-LayerNorm and the first 10 pre-norm blocks (QuickGELU MLP; `mlx_vit.block`, merged qkv), whose outputs after
  blocks 3, 6 and 9 (0-based) are returned; the later blocks and the projection feed nothing;
- text (`MlxClipSeg.text`): the causal CLIP text tower on the unpadded token ids (the end token is the last one: the
  pooled state), final LayerNorm, the bias-free projection to the 512-dim conditional embedding;
- decoder (`MlxClipSeg.decode`): per extracted activation (deepest first) a 768 -> 64 reduction added to the running
  state, FiLM by the text embedding before the first layer, three post-norm transformer layers (4 heads, ReLU MLP),
  the patch tokens back to a 22 x 22 map, and the transposed-convolution head: a 3 x 3 convolution and ReLU, then two
  transposed convolutions whose stride equals their kernel (4), each one a matmul per pixel and a pixel shuffle.
  Output: the mask logits `[B, 352, 352]` in float32.

Linear weights are stored `[in, out]`, the 3 x 3 convolution `[O, 3, 3, I]`; the position table, the head's two
transposed kernels (`[in, 4 * 4 * out]`, with the bias tiled the same way) and the merged qkv projections are made in
the conversion.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core import mlx as mlx_core
from fastforks._core.mlx import mx
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared import mlx_vit

if TYPE_CHECKING:
    import torch

LAYOUT = "clipseg-v1"  # version of `prepare`'s parameter layout (for the conversion cache's file name)
EPS = 1e-5  # fixed: layer_norm_eps of CLIP's towers and the decoder
PATCH = 16  # fixed: the vision tower's patch size
SIZE = 352  # fixed: the processor's input side
GRID = SIZE // PATCH  # fixed: patch tokens per side
EXTRACT = (3, 6, 9)  # fixed: config.extract_layers (0-based blocks whose outputs feed the decoder)
VISION_HEADS = 12
TEXT_HEADS = 8
DECODER_HEADS = 4
TEXT_LAYERS = 12
QUICK_GELU = 1.702  # fixed: QuickGELU(x) = x * sigmoid(1.702 x)
UP = 4  # fixed: kernel and stride of the head's two transposed convolutions (patch size 16 // 4)


def _quick_gelu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x * QUICK_GELU)


quick_gelu = mx.compile(_quick_gelu, shapeless=True)
"""CLIP's QuickGELU in one fused kernel."""


def _linear(state: dict[str, torch.Tensor], k: str, out: dict[str, mx.array], name: str) -> None:
    """`k.weight` `[out, in]` as `name.weight` `[in, out]`, and `k.bias` where there is one."""
    out[name + ".weight"] = _arr(state[k + ".weight"].double().numpy().T)
    if k + ".bias" in state:
        out[name + ".bias"] = _arr(state[k + ".bias"].double().numpy())


def _arr(v: np.ndarray) -> mx.array:
    return mx.array(np.ascontiguousarray(v, dtype=np.float32))


def _layer(state: dict[str, torch.Tensor], k: str, out: dict[str, mx.array], name: str) -> None:
    """One `CLIPSegEncoderLayer` / `CLIPSegDecoderLayer` as the `mlx_vit.block` layout (q, k, v merged)."""
    for n in ("norm1", "norm2"):
        for t in ("weight", "bias"):
            out[f"{name}.{n}.{t}"] = _arr(state[f"{k}.layer_norm{n[-1]}.{t}"].double().numpy())
    a = k + ".self_attn."
    out[name + ".qkv.weight"] = _arr(np.concatenate([state[a + f"{c}_proj.weight"].double().numpy() for c in "qkv"]).T)
    out[name + ".qkv.bias"] = _arr(np.concatenate([state[a + f"{c}_proj.bias"].double().numpy() for c in "qkv"]))
    _linear(state, a + "out_proj", out, name + ".proj")
    _linear(state, k + ".mlp.fc1", out, name + ".fc1")
    _linear(state, k + ".mlp.fc2", out, name + ".fc2")


def _position_table(state: dict[str, torch.Tensor]) -> np.ndarray:
    """The vision position table `[1 + GRID * GRID, C]`: the patch part bicubically resized to the input's grid."""
    import torch  # noqa: PLC0415 - the conversion only (a cache hit builds nothing)
    import torch.nn.functional as F  # noqa: PLC0415

    pos = state["clip.vision_model.embeddings.position_embedding.weight"].double()
    side = round((pos.shape[0] - 1) ** 0.5)
    grid = pos[1:].reshape(1, side, side, -1).permute(0, 3, 1, 2)
    with torch.no_grad():
        grid = F.interpolate(grid, size=(GRID, GRID), mode="bicubic", align_corners=False)
    return torch.cat([pos[:1], grid.permute(0, 2, 3, 1).reshape(GRID * GRID, -1)]).numpy()


def prepare(state: dict[str, Any]) -> dict[str, mx.array]:
    """Checkpoint tensors (transformers' `CLIPSegForImageSegmentation` names) -> the float32 arrays the net uses."""
    out: dict[str, mx.array] = {}
    v = "clip.vision_model."
    w = state[v + "embeddings.patch_embedding.weight"].double().numpy()  # [C, 3, p, p] -> [p * p * 3, C]
    out["patch.weight"] = _arr(w.transpose(2, 3, 1, 0).reshape(-1, w.shape[0]))
    out["cls"] = _arr(state[v + "embeddings.class_embedding"].double().numpy())
    out["pos"] = _arr(_position_table(state))
    for t in ("weight", "bias"):
        out[f"pre_ln.{t}"] = _arr(state[f"{v}pre_layrnorm.{t}"].double().numpy())
    for i in range(max(EXTRACT) + 1):
        _layer(state, f"{v}encoder.layers.{i}", out, f"blocks.{i}")
    t = "clip.text_model."
    out["text.tok"] = _arr(state[t + "embeddings.token_embedding.weight"].double().numpy())
    out["text.pos"] = _arr(state[t + "embeddings.position_embedding.weight"].double().numpy())
    for i in range(TEXT_LAYERS):
        _layer(state, f"{t}encoder.layers.{i}", out, f"text.blocks.{i}")
    for n in ("weight", "bias"):
        out[f"text.ln.{n}"] = _arr(state[f"{t}final_layer_norm.{n}"].double().numpy())
    out["text.proj.weight"] = _arr(state["clip.text_projection.weight"].double().numpy().T)
    d = "decoder."
    for j in range(len(EXTRACT)):
        _linear(state, f"{d}reduces.{j}", out, f"dec.reduce.{j}")
        _layer(state, f"{d}layers.{j}", out, f"dec.blocks.{j}")
    for n in ("film_mul", "film_add"):
        _linear(state, d + n, out, f"dec.{n}")
    c = d + "transposed_convolution."
    out["dec.conv.weight"] = _arr(state[c + "0.weight"].double().numpy().transpose(0, 2, 3, 1))
    out["dec.conv.bias"] = _arr(state[c + "0.bias"].double().numpy())
    for name, idx in (("up1", 2), ("up2", 4)):  # stride == kernel: [in, out, k, k] -> [in, (kh, kw, out)]
        k = state[f"{c}{idx}.weight"].double().numpy()
        out[f"dec.{name}.weight"] = _arr(k.transpose(0, 2, 3, 1).reshape(k.shape[0], -1))
        out[f"dec.{name}.bias"] = _arr(np.tile(state[f"{c}{idx}.bias"].double().numpy(), UP * UP))
    return out


def _norm(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    return auto_layer_norm(x, p[k + ".weight"], p[k + ".bias"], EPS)


def _mm(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    return mx.addmm(p[k + ".bias"], x.astype(p[k + ".weight"].dtype), p[k + ".weight"])


def _split(x: mx.array, heads: int) -> mx.array:
    b, n, c = x.shape
    return x.reshape(b, n, heads, c // heads).transpose(0, 2, 1, 3)


def _attn(p: dict[str, mx.array], k: str, x: mx.array, heads: int, mask: str | None = None) -> mx.array:
    """The packed-qkv attention of block `k` on `[B, N, C]`, projected."""
    b, n, c = x.shape
    q, kk, v = (_split(a, heads) for a in mx.split(_mm(p, k + ".qkv", x), 3, axis=-1))
    o = mlx_core.attention(q, kk, v, scale=(c // heads) ** -0.5, mask=mask)
    return _mm(p, k + ".proj", o.transpose(0, 2, 1, 3).reshape(b, n, c))


def _text_block(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    """A pre-norm block of the text tower: causal attention, QuickGELU MLP."""
    x = x + _attn(p, k, _norm(p, k + ".norm1", x), TEXT_HEADS, "causal")
    return x + _mm(p, k + ".fc2", quick_gelu(_mm(p, k + ".fc1", _norm(p, k + ".norm2", x))))


def _decoder_block(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    """A post-norm block of the decoder: attention, ReLU MLP."""
    x = _norm(p, k + ".norm1", x + _attn(p, k, x, DECODER_HEADS))
    return _norm(p, k + ".norm2", x + _mm(p, k + ".fc2", mx.maximum(_mm(p, k + ".fc1", x), 0)))


def _up(p: dict[str, mx.array], k: str, x: mx.array) -> mx.array:
    """A transposed convolution with stride = kernel = `UP` of `[B, H, W, I]`: `[B, H * UP, W * UP, O]`."""
    b, h, w, _ = x.shape
    y = _mm(p, k, x).reshape(b, h, w, UP, UP, -1)
    return y.transpose(0, 1, 3, 2, 4, 5).reshape(b, h * UP, w * UP, -1)


class MlxClipSeg:
    """The vision tower, text tower and decoder of the converted arrays `p`, in `dtype`."""

    def __init__(self, p: dict[str, mx.array], dtype: str) -> None:
        """`p`: `prepare`'s arrays in `dtype` (from the conversion cache)."""
        self.p = p
        self.dtype = mlx_core.DTYPES[dtype]

    def encode(self, x: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """Normalised `[B, 3, 352, 352]` -> the vision tower's outputs after blocks 3, 6, 9: `[B, 1 + 22 * 22, 768]`."""
        p = self.p
        t = mx.matmul(mlx_vit.patches(x.astype(self.dtype), PATCH), p["patch.weight"])
        cls = mx.broadcast_to(p["cls"], (t.shape[0], 1, t.shape[-1]))
        t = _norm(p, "pre_ln", mx.concatenate([cls, t], axis=1) + p["pos"])
        _, hs = mlx_vit.blocks(
            p, max(EXTRACT) + 1, VISION_HEADS, EPS, t, tuple(i + 1 for i in EXTRACT), act=quick_gelu, bounded=True
        )
        return hs[0], hs[1], hs[2]

    def text(self, ids: np.ndarray) -> mx.array:
        """Token ids `[n]` (start ... end, unpadded) -> the projected text embedding `[1, 512]`."""
        p = self.p
        n = len(ids)
        x = mx.take(p["text.tok"], mx.array(ids.astype(np.int32)), axis=0)[None] + p["text.pos"][:n]
        for i in range(TEXT_LAYERS):
            x = _text_block(p, f"text.blocks.{i}", x)
        pooled = _norm(p, "text.ln", x)[:, int(np.argmax(ids))]  # the end token has the largest id
        return mx.matmul(pooled, p["text.proj.weight"])

    def decode(self, acts: tuple[mx.array, ...], cond: mx.array) -> mx.array:
        """The activations (extraction order: blocks 3, 6, 9) and the text embedding `[B, 512]` -> `[B, 352, 352]`."""
        p = self.p
        out = mx.zeros(())
        for j, act in enumerate(acts[::-1]):
            out = _mm(p, f"dec.reduce.{j}", act) + out
            if j == 0:  # config.conditional_layer
                out = _mm(p, "dec.film_mul", cond)[:, None] * out + _mm(p, "dec.film_add", cond)[:, None]
            out = _decoder_block(p, f"dec.blocks.{j}", out)
        b, _, c = out.shape
        y = out[:, 1:].reshape(b, GRID, GRID, c)
        y = mx.maximum(mx.conv2d(y, p["dec.conv.weight"], padding=1) + p["dec.conv.bias"], 0)
        y = mx.maximum(_up(p, "dec.up1", y), 0)
        return _up(p, "dec.up2", y)[..., 0].astype(mx.float32)

    # the runner's NumPy boundary: the features stay float32 host arrays between the two calls (the task API's)
    def embed(self, x: mx.array) -> dict[str, np.ndarray]:
        """The extracted activations `layer3`, `layer6`, `layer9` (float32) of a normalised `[B, 3, 352, 352]` array."""
        hs = [h.astype(mx.float32) for h in self.encode(x)]
        mx.eval(*hs)
        return {f"layer{i}": np.array(h) for i, h in zip(EXTRACT, hs, strict=True)}

    def segment(self, features: dict[str, np.ndarray], cond: mx.array) -> np.ndarray:
        """`features` of `embed` and the text embedding -> the logits `[B, 352, 352]` float32."""
        y = self.decode(tuple(mx.array(features[f"layer{i}"]) for i in EXTRACT), cond).astype(mx.float32)
        mx.eval(y)
        return np.array(y)
