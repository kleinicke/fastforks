"""CLIP and SigLIP 2 on Apple MLX (`device="mlx"`): both towers in MLX array operations, hand-written.

The maths of the transformers `CLIPModel` / `SiglipModel`, on `fastforks.shared.mlx_vit`'s blocks (pre-norm,
packed qkv):

- vision, CLIP: the patch convolution (no bias) as one GEMM, the class token and position table, `pre_layrnorm`,
  the blocks with QuickGELU, `post_layernorm` of the class token, the projection
- vision, SigLIP 2: the patch GEMM with its bias, the position table, the blocks with tanh GELU, `post_layernorm`, the
  attention-pooling head (one learned probe attends over the tokens: the probe's query is converted once)
- text, CLIP: token + position embeddings, causal blocks, the end-of-text token only through `final_layer_norm`
  (a per-token norm: taken before it, bit-identical, 1 / L of the work), the projection
- text, SigLIP 2: the same without the mask, the last position, the linear head

Descriptors are L2-normalised in float32. Convolution, projection and MLP weights run in the run dtype; LayerNorm
statistics and the softmax accumulate in float32 inside MLX's kernels, the activation functions in float32.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import convert_cached, metal_kernel, mx
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared import mlx_vit

if TYPE_CHECKING:
    import torch

    from fastforks.retrieval._runner import Context

__all__ = ["Engine", "prepare"]

LAYOUT = "image-text-v1"
HEAD_DIM = 64  # every tower of the five checkpoints
EPS = {"clip": 1e-5, "siglip": 1e-6}  # the configs' layer_norm_eps


def _quick_gelu(x: mx.array) -> mx.array:
    y = x.astype(mx.float32)
    return (y * mx.sigmoid(1.702 * y)).astype(x.dtype)


_GELU_TANH = metal_kernel(
    name="gelu_tanh",
    input_names=["x"],
    output_names=["out"],
    source="""
    uint i = thread_position_in_grid.x;
    float y = float(x[i]);
    float u = metal::clamp(0.7978845608028654f * (y + 0.044715f * y * y * y), -10.0f, 10.0f);
    out[i] = T(0.5f * y * (1.0f + metal::fast::tanh(u)));
    """,
)


def gelu_tanh(x: mx.array) -> mx.array:
    """The tanh GELU in float32 registers, one pass.

    A hand-written kernel: the compiled elementwise graph takes 0.25 ms on the 256 x 4304 float16 activations of a
    SigLIP 2 so400m block, this 0.08 ms (27 blocks: 4.6 ms of a 66 ms forward).
    """
    return _GELU_TANH(
        inputs=[x],
        template=[("T", x.dtype)],
        grid=(x.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]


quick_gelu = mx.compile(_quick_gelu, shapeless=True)
ACT = {"clip": quick_gelu, "siglip": gelu_tanh}


def _np(state: dict[str, torch.Tensor], key: str) -> np.ndarray:
    return state[key].detach().double().numpy()


def _put(out: dict[str, mx.array], key: str, a: np.ndarray) -> None:
    out[key] = mx.array(np.ascontiguousarray(a, dtype=np.float32))


def _layers(state: dict[str, torch.Tensor], src: str, dst: str, out: dict[str, mx.array]) -> None:
    """The encoder layers of the tower `src` -> `<dst>blocks.<i>.*` in `mlx_vit`'s layout (linears `[in, out]`)."""
    n = 1 + max(int(k.split(".")[3]) for k in state if k.startswith(f"{src}encoder.layers."))
    for i in range(n):
        s, d = f"{src}encoder.layers.{i}.", f"{dst}blocks.{i}."
        attn = [(_np(state, f"{s}self_attn.{p}_proj.weight"), _np(state, f"{s}self_attn.{p}_proj.bias")) for p in "qkv"]
        _put(out, d + "qkv.weight", np.concatenate([w for w, _ in attn]).T)
        _put(out, d + "qkv.bias", np.concatenate([b for _, b in attn]))
        for tag, name in (("proj", "self_attn.out_proj"), ("fc1", "mlp.fc1"), ("fc2", "mlp.fc2")):
            _put(out, d + tag + ".weight", _np(state, f"{s}{name}.weight").T)
            _put(out, d + tag + ".bias", _np(state, f"{s}{name}.bias"))
        for tag, name in (("norm1", "layer_norm1"), ("norm2", "layer_norm2")):
            for leaf in ("weight", "bias"):
                _put(out, f"{d}{tag}.{leaf}", _np(state, f"{s}{name}.{leaf}"))


def _norm(state: dict[str, torch.Tensor], src: str, dst: str, out: dict[str, mx.array]) -> None:
    for leaf in ("weight", "bias"):
        _put(out, f"{dst}.{leaf}", _np(state, f"{src}.{leaf}"))


def prepare(state: dict[str, Any], kind: str) -> dict[str, mx.array]:
    """The checkpoint's tensors (`vision_model.*`, `text_model.*`, the projections) -> this layout's float32 arrays.

    `v.*` is the vision tower, `t.*` the text tower, `scale` / `bias` the checkpoint's logit scale and bias.
    """
    out: dict[str, mx.array] = {}
    v, t = "vision_model.", "text_model."
    _layers(state, v, "v.", out)
    _layers(state, t, "t.", out)
    emb = _np(state, v + "embeddings.patch_embedding.weight")  # [C, 3, p, p]
    pos = _np(state, v + "embeddings.position_embedding.weight")
    _put(out, "v.patch.weight", emb.transpose(2, 3, 1, 0).reshape(-1, emb.shape[0]))  # rows (ph, pw, c), `patches`
    _norm(state, v + "post_layernorm", "v.post", out)
    _put(out, "t.tok", _np(state, t + "embeddings.token_embedding.weight"))
    _put(out, "t.pos", _np(state, t + "embeddings.position_embedding.weight"))
    _norm(state, t + "final_layer_norm", "t.final", out)
    if kind == "clip":
        _put(out, "v.table", np.concatenate([_np(state, v + "embeddings.class_embedding")[None] + pos[:1], pos[1:]]))
        _norm(state, v + "pre_layrnorm", "v.pre", out)
        _put(out, "v.proj", _np(state, "visual_projection.weight").T)
        _put(out, "t.proj", _np(state, "text_projection.weight").T)
    else:
        _put(out, "v.table", pos + _np(state, v + "embeddings.patch_embedding.bias"))
        h = v + "head."
        w, b = _np(state, h + "attention.in_proj_weight"), _np(state, h + "attention.in_proj_bias")
        c = w.shape[1]
        probe = _np(state, h + "probe").reshape(c)
        _put(out, "v.head.q", w[:c] @ probe + b[:c])  # the probe's query: one vector
        _put(out, "v.head.kv.weight", w[c:].T)
        _put(out, "v.head.kv.bias", b[c:])
        _put(out, "v.head.out.weight", _np(state, h + "attention.out_proj.weight").T)
        _put(out, "v.head.out.bias", _np(state, h + "attention.out_proj.bias"))
        _norm(state, h + "layernorm", "v.head.ln", out)
        for tag in ("fc1", "fc2"):
            _put(out, f"v.head.{tag}.weight", _np(state, f"{h}mlp.{tag}.weight").T)
            _put(out, f"v.head.{tag}.bias", _np(state, f"{h}mlp.{tag}.bias"))
        _put(out, "t.head.weight", _np(state, t + "head.weight").T)
        _put(out, "t.head.bias", _np(state, t + "head.bias"))
    return out


def _l2(x: mx.array) -> mx.array:
    x = x.astype(mx.float32)
    return x * mx.rsqrt(mx.maximum(mx.sum(x * x, axis=-1, keepdims=True), 1e-24))


class Engine:
    """The loaded network: the converted arrays of both towers and their forwards."""

    def __init__(self, ctx: Context) -> None:
        """Convert (a first load) or read the cached weights."""
        self.kind = kind = ctx.params.kind
        self.dtype = getattr(mx, ctx.dtype)

        def build() -> tuple[dict[str, mx.array], dict[str, float]]:
            state = ctx.state_dict(1, strip="")
            cfg = {
                "scale": float(state["logit_scale"].exp()),
                "bias": float(state["logit_bias"]) if "logit_bias" in state else 0.0,
            }
            return prepare(state, kind), cfg

        found = convert_cached(ctx, LAYOUT, build, dtype=ctx.dtype, weights=1)
        self.scale, self.bias = found.config["scale"], found.config["bias"]
        a = found.arrays
        self.v = {k[2:]: x for k, x in a.items() if k.startswith("v.")}
        self.t = {k[2:]: x for k, x in a.items() if k.startswith("t.")}
        self.patch = round((self.v["patch.weight"].shape[0] // 3) ** 0.5)
        self.vision_heads = self.v["blocks.0.qkv.bias"].shape[0] // 3 // HEAD_DIM
        self.text_heads = self.t["blocks.0.qkv.bias"].shape[0] // 3 // HEAD_DIM
        self.vision_depth, self.text_depth = mlx_vit.depth_of(self.v), mlx_vit.depth_of(self.t)
        mx.eval(self.v)  # the text tower is read when the first text is encoded

    def image(self, x: mx.array) -> mx.array:
        """Normalised `[B, 3, S, S]` -> L2-normalised descriptors `[B, dim]` (float32)."""
        p, clip = self.v, self.kind == "clip"
        t = mlx_vit.patches(x.astype(self.dtype), self.patch) @ p["patch.weight"]
        if clip:
            cls = mx.broadcast_to(p["table"][:1], (t.shape[0], 1, t.shape[-1]))
            t = mx.concatenate([cls, t + p["table"][1:]], axis=1)
            t = auto_layer_norm(t, p["pre.weight"], p["pre.bias"], EPS["clip"])
        else:
            t = t + p["table"]
        t, _ = mlx_vit.blocks(
            p, self.vision_depth, self.vision_heads, EPS[self.kind], t, (), act=ACT[self.kind], bounded=True
        )
        if clip:
            c = auto_layer_norm(t[:, 0], p["post.weight"], p["post.bias"], EPS["clip"])
            return _l2(c @ p["proj"])
        t = auto_layer_norm(t, p["post.weight"], p["post.bias"], EPS["siglip"])
        return _l2(self._pool(t))

    def _pool(self, t: mx.array) -> mx.array:
        """SigLIP 2's attention-pooling head: the probe attends over the tokens `t` `[B, N, C]`."""
        p, h = self.v, self.vision_heads
        b, n, c = t.shape
        d = c // h
        q = mx.broadcast_to(p["head.q"].reshape(1, h, 1, d), (b, h, 1, d)).astype(t.dtype)
        kv = mx.addmm(p["head.kv.bias"], t, p["head.kv.weight"]).reshape(b, n, 2, h, d).transpose(2, 0, 3, 1, 4)
        o = mx.fast.scaled_dot_product_attention(q, kv[0], kv[1], scale=d**-0.5)
        o = mx.addmm(p["head.out.bias"], o.transpose(0, 2, 1, 3).reshape(b, 1, c), p["head.out.weight"])
        r = auto_layer_norm(o, p["head.ln.weight"], p["head.ln.bias"], EPS["siglip"]).astype(p["head.fc1.weight"].dtype)
        r = mx.addmm(
            p["head.fc2.bias"], gelu_tanh(mx.addmm(p["head.fc1.bias"], r, p["head.fc1.weight"])), p["head.fc2.weight"]
        )
        return (o + r)[:, 0]

    def text(self, ids: np.ndarray) -> mx.array:
        """Token ids `[N, L]` (CLIP: the end token is the highest id) -> unit embeddings `[N, dim]` (float32)."""
        p, clip = self.t, self.kind == "clip"
        n, length = ids.shape
        t = mx.take(p["tok"], mx.array(ids.astype(np.int32)), axis=0) + p["pos"][:length]
        depth = self.text_depth - 1
        t, _ = mlx_vit.blocks(
            p, depth, self.text_heads, EPS[self.kind], t, (), act=ACT[self.kind], mask="causal" if clip else None
        )
        last = mx.array(ids.argmax(axis=-1).astype(np.int32)) if clip else mx.full((n,), length - 1, dtype=mx.int32)
        t = self._pooled(t, last, causal=clip)
        t = auto_layer_norm(t, p["final.weight"], p["final.bias"], EPS[self.kind]).astype(p["tok"].dtype)
        if clip:
            return _l2(t @ p["proj"])
        return _l2(mx.addmm(p["head.bias"], t, p["head.weight"]))

    def _pooled(self, t: mx.array, last: mx.array, *, causal: bool) -> mx.array:
        """The last block, for the pooled token only: `[N, L, C]` tokens, positions `last` `[N]` -> `[N, C]`.

        Nothing after the last block reads another position, so its query, output projection and MLP are computed for
        that one token (keys and values of all tokens: the same numbers as the whole block, 1 / depth of the work less).
        """
        p, heads, eps = self.t, self.text_heads, EPS[self.kind]
        b = f"blocks.{self.text_depth - 1}."
        n, length, c = t.shape
        w, bias = p[b + "qkv.weight"], p[b + "qkv.bias"]
        h = auto_layer_norm(t, p[b + "norm1.weight"], p[b + "norm1.bias"], eps).astype(w.dtype)
        at = last.reshape(n, 1, 1)
        q = mx.addmm(bias[:c], mx.take_along_axis(h, at, axis=1), w[:, :c]).reshape(n, 1, heads, c // heads)
        kv = mx.addmm(bias[c:], h, w[:, c:]).reshape(n, length, 2, heads, c // heads).transpose(2, 0, 3, 1, 4)
        mask = (mx.arange(length)[None, :] <= last[:, None])[:, None, None, :] if causal else None
        o = mx.fast.scaled_dot_product_attention(
            q.transpose(0, 2, 1, 3), kv[0], kv[1], scale=(c // heads) ** -0.5, mask=mask
        )
        x = mx.take_along_axis(t, at, axis=1) + mx.addmm(
            p[b + "proj.bias"], o.transpose(0, 2, 1, 3).reshape(n, 1, c), p[b + "proj.weight"]
        )
        h = auto_layer_norm(x, p[b + "norm2.weight"], p[b + "norm2.bias"], eps).astype(p[b + "proj.weight"].dtype)
        act = ACT[self.kind](mx.addmm(p[b + "fc1.bias"], h, p[b + "fc1.weight"]))
        return (x + mx.addmm(p[b + "fc2.bias"], act, p[b + "fc2.weight"]))[:, 0]
