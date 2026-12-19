"""ViT building blocks on Apple MLX (`device="mlx"`), shared by the MLX ports of the ViT families.

Pure functions of arrays and a flat parameter dict in one layout, which every port's conversion produces:

    blocks.<i>.norm1.weight / .bias, blocks.<i>.norm2.weight / .bias
    blocks.<i>.qkv.weight [C, 3 C] / .bias      q, k, v projections packed (linear weights are stored `[in, out]`)
    blocks.<i>.proj.weight / .bias              attention output projection, LayerScale folded in
    blocks.<i>.fc1.* , blocks.<i>.fc2.*         GELU MLP (LayerScale folded into fc2), or
    blocks.<i>.w12.* , blocks.<i>.w3.*          SwiGLU: `silu(first half of w12) * second half`, then w3

Attention is MLX's fused `scaled_dot_product_attention` (the softmax accumulates in float32 there); LayerNorm is
`mx.fast.layer_norm` (float32 statistics inside its kernel). So float16 weights and activations keep float32 where the
torch fp16 runners have it. RoPE (`rope_tables`, DINOv3) rotates q and k of every token with tables whose prefix rows
are cos 1 / sin 0, which leaves cls and register tokens as they are without slicing the token axis.
"""
# ruff: noqa: ANN001, ANN201, PLR0913 - array-in / array-out maths functions (positional
# arrays, as the torch forwards they mirror); shapes are in the docstrings

from __future__ import annotations

import math
from collections import OrderedDict
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core import mlx as mlx_core
from fastforks._core.lazy import lazy
from fastforks._core.mlx import mx, to_mx, to_torch
from fastforks._core.np_checkpoint import np32
from fastforks.kernels.graph_mlx.ops import auto_layer_norm
from fastforks.shared.mlx_port import tap

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch
    import torch.nn.functional as F
else:
    torch = lazy("torch")
    F = lazy("torch.nn.functional")

__all__ = [
    "DinoFeatureEngine",
    "DinoLinearProbe",
    "Stepped",
    "attention",
    "block",
    "blocks",
    "depth_of",
    "dinov2_layers",
    "dinov2_params",
    "dinov2_table",
    "gelu",
    "gelu_tanh",
    "norm_rope_qkv",
    "patches",
    "rope_qkv",
    "rope_tables",
    "rotate",
    "swiglu",
    "transformer_params",
]


def depth_of(p: dict[str, mx.array]) -> int:
    """Number of blocks in a parameter dict of this layout."""
    return 1 + max(int(k.split(".")[1]) for k in p if k.startswith("blocks."))


def patches(x: mx.array, patch: int) -> mx.array:
    """`[B, 3, H, W]` -> `[B, N, patch * patch * 3]` (rows, columns, channels within a patch).

    With the patch convolution's weight as `[patch * patch * 3, C]`, the embedding is one matmul.
    """
    b, c, h, w = x.shape
    h0, w0 = h // patch, w // patch
    x = x.reshape(b, c, h0, patch, w0, patch).transpose(0, 2, 4, 3, 5, 1)
    return x.reshape(b, h0 * w0, patch * patch * c)


def _gelu(x: mx.array) -> mx.array:
    y = x.astype(mx.float32)
    return (y * (0.5 + 0.5 * mx.erf(y * 0.7071067811865476))).astype(x.dtype)


gelu = mx.compile(_gelu, shapeless=True)
"""Exact (erf) GELU, as torch's default: one fused kernel that computes in float32 (as `mlx_graph`'s; five passes
uncompiled, MoGe ViT-S 994x1482 float16 282 -> 277 ms; `1 + erf` of a negative input cancels in float16)."""

_GELU_TANH = mlx_core.metal_kernel(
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
    """The tanh GELU (torch's `approximate="tanh"`) in float32 registers, one pass, rounded once.

    A hand-written kernel: MLX's `tanh` is the precise one, and the compiled elementwise graph took 0.14 ms on the
    196 x 4304 float16 activations of a SigLIP 2 so400m block, this 0.05 ms (MPS: 0.03). `fast::tanh` is within
    5e-7 of float64 on its argument clamped to +-10 (where float32 tanh is 1); unclamped it overflows to NaN from 11.
    """
    return _GELU_TANH(
        inputs=[x],
        template=[("T", x.dtype)],
        grid=(x.size, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]


def rope_tables(cos: mx.array, sin: mx.array, prefix: int) -> tuple[mx.array, mx.array]:
    """`(cos, sin)` `[N, D]` of the patch tokens -> `[prefix + N, D]` with identity rows for the prefix tokens."""
    d = cos.shape[1]
    return (
        mx.concatenate([mx.ones((prefix, d), cos.dtype), cos]),
        mx.concatenate([mx.zeros((prefix, d), sin.dtype), sin]),
    )


def rotate(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """RoPE `x * cos + rotate_half(x) * sin` over the last axis (`rotate_half([a, b]) = [-b, a]`)."""
    a, b = mx.split(x, 2, axis=-1)
    return x * cos + mx.concatenate([-b, a], axis=-1) * sin


_ROPE_QKV = mlx_core.metal_kernel(
    name="vit_rope_qkv",
    input_names=["qkv", "cos", "sin"],
    output_names=["q", "k", "v"],
    source="""
        // One thread per (token n, batch b, head h, pair j < D / 2): elements j and j + D / 2 of q, k (rotated) and v.
        // The token count is a shape, not a template value (that compiles a kernel per image size); batch and token
        // are grid axes of their own, so no thread divides by it.
        constexpr uint HALF = D / 2;
        uint x = thread_position_in_grid.x, n = thread_position_in_grid.y, batch = thread_position_in_grid.z;
        uint j = x % HALF, h = x / HALF, r = batch * uint(cos_shape[0]) + n;
        uint i = r * 3 * C + h * D + j, o = r * C + h * D + j, t = n * D + j;
        float c0 = cos[t], c1 = cos[t + HALF], s0 = sin[t], s1 = sin[t + HALF];
        float a = qkv[i], b = qkv[i + HALF];
        q[o] = T(a * c0 - b * s0);
        q[o + HALF] = T(b * c1 + a * s1);
        a = qkv[i + C];
        b = qkv[i + C + HALF];
        k[o] = T(a * c0 - b * s0);
        k[o + HALF] = T(b * c1 + a * s1);
        v[o] = qkv[i + 2 * C];
        v[o + HALF] = qkv[i + 2 * C + HALF];
    """,
)


def rope_qkv(qkv: mx.array, cos: mx.array, sin: mx.array, heads: int) -> tuple[mx.array, mx.array, mx.array]:
    """Packed `[B, N, 3 C]` -> `(q, k, v)` `[B, heads, N, D]`, q and k rotated (`rotate`) by `[N, D]` tables.

    One Metal pass: the rotation in float32 registers, rounded once (MLX's ops round `x * cos`, the rotated half
    times `sin` and their sum in float16, and take five passes plus the copy of the strided v). The outputs are
    `[B, N, heads, D]` arrays seen as `[B, heads, N, D]`: MLX's attention reads that layout as fast as its own and
    writes its output so, which makes the transpose back to tokens free (ViT-H+, 8 x 1029 tokens, float16, M1 Pro:
    6.1 ms -> 1.0 ms).
    """
    b, n, c3 = qkv.shape
    c = c3 // 3
    d = c // heads
    if qkv.size >= 2**32 and b > 1:  # the kernel indexes with 32-bit `uint`
        parts = [rope_qkv(qkv[: b // 2], cos, sin, heads), rope_qkv(qkv[b // 2 :], cos, sin, heads)]
        return tuple(mx.concatenate([u, w]) for u, w in zip(*parts, strict=True))
    tx = d // 2
    outs = _ROPE_QKV(
        inputs=[mx.contiguous(qkv), cos, sin],
        template=[("T", qkv.dtype), ("C", c), ("D", d)],
        grid=(tx * heads, n, b),
        threadgroup=(tx * max(1, min(heads, 256 // tx)), 1, 1),
        output_shapes=[(b, n, heads, d)] * 3,
        output_dtypes=[qkv.dtype] * 3,
    )
    return tuple(o.transpose(0, 2, 1, 3) for o in outs)


_NORM_ROPE_QKV = mlx_core.metal_kernel(
    name="vit_norm_rope_qkv",
    input_names=["qkv", "cos", "sin", "nw", "nb", "eps"],
    output_names=["q", "k", "v"],
    source="""
        // As `vit_rope_qkv` (one thread per pair j < D / 2 of a head), with q and k normalised over the head's D
        // channels first (MODE 0 LayerNorm with bias, 1 RMSNorm as `mx.fast.rms_norm`; float32 statistics in two
        // passes through threadgroup memory, weight `nw` and bias `nb` `[2, D]`: q's, k's). The packed rows are C (q)
        // + 2 KC (k, v) wide: KC < C is grouped-query attention, the threads of the heads past the k / v heads then
        // only do q.
        constexpr uint HALF = D / 2;
        uint x = thread_position_in_grid.x, n = thread_position_in_grid.y, batch = thread_position_in_grid.z;
        uint lane = thread_position_in_threadgroup.x;
        uint j = x % HALF, h = x / HALF, r = batch * uint(cos_shape[0]) + n;
        uint i = r * (C + 2 * KC) + h * D + j, o = r * C + h * D + j, ok = r * KC + h * D + j, t = n * D + j;
        uint head = lane - j;
        bool kv = h * D < KC;
        threadgroup float red[2 * TG];
        float qa = qkv[i], qb = qkv[i + HALF], ka = 0.0f, kb = 0.0f;
        if (kv) {
            ka = qkv[i + C];
            kb = qkv[i + C + HALF];
            v[ok] = qkv[i + C + KC];
            v[ok + HALF] = qkv[i + C + KC + HALF];
        }
        float mq = 0.0f, mk = 0.0f;
        if (MODE == 0) {
            red[lane] = qa + qb;
            red[TG + lane] = ka + kb;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = 0; e < HALF; ++e) { mq += red[head + e]; mk += red[TG + head + e]; }
            mq /= float(D);
            mk /= float(D);
            qa -= mq; qb -= mq; ka -= mk; kb -= mk;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        red[lane] = qa * qa + qb * qb;
        red[TG + lane] = ka * ka + kb * kb;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float vq = 0.0f, vk = 0.0f;
        for (uint e = 0; e < HALF; ++e) { vq += red[head + e]; vk += red[TG + head + e]; }
        float iq = metal::rsqrt(vq / float(D) + eps[0]), ik = metal::rsqrt(vk / float(D) + eps[0]);
        float c0 = cos[t], c1 = cos[t + HALF], s0 = sin[t], s1 = sin[t + HALF];
        for (uint part = 0; part < (kv ? 2 : 1); ++part) {
            float a = (part == 0 ? qa : ka) * (part == 0 ? iq : ik), b = (part == 0 ? qb : kb) * (part == 0 ? iq : ik);
            if (MODE == 0) {
                a = a * nw[part * D + j] + nb[part * D + j];
                b = b * nw[part * D + j + HALF] + nb[part * D + j + HALF];
            } else {  // `mx.fast.rms_norm`: x * inverse norm rounded to T, then times the weight, rounded again
                a = float(T(float(T(a)) * nw[part * D + j]));
                b = float(T(float(T(b)) * nw[part * D + j + HALF]));
            }
            float u, z;
            if (BF) {  // upstream rotates in bfloat16: the norm's output (rounded to T), each product and the sum
                a = BFR(float(T(a)));
                b = BFR(float(T(b)));
                u = BFR(BFR(a * c0) + BFR(-b * s0));
                z = BFR(BFR(b * c1) + BFR(a * s1));
            } else {
                u = a * c0 - b * s0;
                z = b * c1 + a * s1;
            }
            if (part == 0) { q[o] = T(u); q[o + HALF] = T(z); }
            else { k[ok] = T(u); k[ok + HALF] = T(z); }
        }
    """,
    header="static inline float BFR(float v) { return float(bfloat16_t(v)); }",
)


def norm_rope_qkv(
    qkv: mx.array,
    cos: mx.array,
    sin: mx.array,
    heads: int,
    norm: tuple[mx.array, mx.array | None],
    eps: float = 1e-5,
    *,
    rms: bool = False,
    bf16: bool = False,
) -> tuple[mx.array, mx.array, mx.array]:
    """`rope_qkv` with a norm of q and k before the rotation: packed `[B, N, C + 2 KC]` -> `(q, k, v)`.

    `q`: `[B, heads, N, D]`, `k` and `v`: `[B, KC / D, N, D]` (`KC = C` unless grouped-query attention). `norm`:
    `(weight, bias)` `[2, D]` (q's, k's) of a LayerNorm over each head's channels, or with `rms` an RMSNorm (the bias
    unused, may be None), with `eps`. One pass instead of the norm's float32 chain, the rotation's elementwise ops and
    the copy of v; float32 registers throughout, rounded once. `bf16`: the rotation as upstream's bfloat16 ops (the
    norm's output rounded to the input dtype, then to bfloat16, each product and the sum rounded to bfloat16).
    """
    b, n, width = qkv.shape
    d = norm[0].shape[-1]
    c = heads * d
    kc = (width - c) // 2
    if qkv.size >= 2**32 and b > 1:  # the kernel indexes with 32-bit `uint`
        parts = [
            norm_rope_qkv(qkv[: b // 2], cos, sin, heads, norm, eps, rms=rms, bf16=bf16),
            norm_rope_qkv(qkv[b // 2 :], cos, sin, heads, norm, eps, rms=rms, bf16=bf16),
        ]
        return tuple(mx.concatenate([u, w]) for u, w in zip(*parts, strict=True))
    nw = norm[0].astype(mx.float32)
    nb = nw if norm[1] is None else norm[1].astype(mx.float32)
    tx = d // 2
    tg = tx * max(1, min(heads, 256 // tx))
    outs = _NORM_ROPE_QKV(
        inputs=[mx.contiguous(qkv), cos, sin, nw, nb, mx.array([eps], mx.float32)],
        template=[("T", qkv.dtype), ("C", c), ("KC", kc), ("D", d), ("TG", tg), ("MODE", int(rms)), ("BF", bf16)],
        grid=(tx * heads, n, b),
        threadgroup=(tg, 1, 1),
        output_shapes=[(b, n, heads, d), (b, n, kc // d, d), (b, n, kc // d, d)],
        output_dtypes=[qkv.dtype] * 3,
    )
    return tuple(o.transpose(0, 2, 1, 3) for o in outs)


_SWIGLU = mlx_core.metal_kernel(
    name="vit_swiglu",
    input_names=["x"],
    output_names=["out"],
    source="""
        // One thread per (row, V consecutive channels of the F outputs): silu(gate) * up in float32 registers.
        uint j = thread_position_in_grid.x * V, r = thread_position_in_grid.y;
        uint i = r * 2 * F + j, o = r * F + j;
        for (uint e = 0; e < V; ++e) {
            float g = x[i + e], u = x[i + F + e];
            out[o + e] = T(g / (1.0f + metal::exp(-g)) * u);
        }
    """,
)


def swiglu(x: mx.array) -> mx.array:
    """`[..., 2 F]` -> `[..., F]`: `silu(first half) * second half`, the SwiGLU gate of a packed `w12` output.

    One Metal pass in float32 registers, rounded once (MLX's ops: split, sigmoid and two products, four passes over
    the large `[B, N, 2 F]` activations rounded three times; ViT-H+, 8 x 1029 tokens, float16, M1 Pro: 4.8 ms ->
    1.6 ms; `mx.compile` of those ops 1.8 ms, still in float16).
    """
    *lead, f2 = x.shape
    f = f2 // 2
    rows = x.size // f2
    if x.size >= 2**32 and rows > 1:  # the kernel indexes with 32-bit `uint`
        flat = x.reshape(rows, f2)
        return mx.concatenate([swiglu(flat[: rows // 2]), swiglu(flat[rows // 2 :])]).reshape(*lead, f)
    vec = 4 if f % 4 == 0 else 1
    return _SWIGLU(
        inputs=[mx.contiguous(x)],
        template=[("T", x.dtype), ("F", f), ("V", vec)],
        grid=(f // vec, rows, 1),
        threadgroup=(min(256, f // vec), 1, 1),
        output_shapes=[(*lead, f)],
        output_dtypes=[x.dtype],
    )[0]


def attention(qkv: mx.array, heads: int, rope=None, norm=None, mask=None, *, fused: bool = False) -> mx.array:
    """Packed `[B, N, 3 C]` -> `[B, N, C]`; `rope`: `(cos, sin)` `[N, C / heads]` applied to q and k.

    `norm`: `(weight, bias)` `[2, C / heads]` of the LayerNorms (torch's default eps) over each head's channels of
    q and of k, before the rotation (Depth Anything 3's any-view blocks). `mask`: `"causal"` or an additive array
    (CLIP's text tower). Written out, with float32 statistics:
    `mx.fast.layer_norm` takes its time per row, and these are `2 * heads * N` rows of one head's channels (ViT-g,
    865 tokens, float16: 2.5 ms of a 16 ms block, 0.7 ms like this).
    `fused`: the rotation by the `rope_qkv` kernel, with `norm` the `norm_rope_qkv` one (opt-in per family, as it
    rounds differently).
    """
    b, n, c3 = qkv.shape
    d = c3 // (3 * heads)
    if fused and rope is not None and d % 2 == 0 and tuple(rope[0].shape) == (n, d):
        cos, sin = rope
        q, k, v = rope_qkv(qkv, cos, sin, heads) if norm is None else norm_rope_qkv(qkv, cos, sin, heads, norm)
        sdpa = mlx_core.attention if q.dtype == mx.float32 else mx.fast.scaled_dot_product_attention
        return sdpa(q, k, v, scale=d**-0.5, mask=mask).transpose(0, 2, 1, 3).reshape(b, n, heads * d)
    qkv = qkv.reshape(b, n, 3, heads, d).transpose(2, 0, 3, 1, 4)
    q, k = qkv[0], qkv[1]
    if norm is not None:
        y = qkv[:2].astype(mx.float32)
        y = y - mx.mean(y, axis=-1, keepdims=True)
        y = y * mx.rsqrt(mx.mean(y * y, axis=-1, keepdims=True) + 1e-5)
        w, bias = (a.astype(mx.float32).reshape(2, 1, 1, 1, d) for a in norm)
        y = (y * w + bias).astype(qkv.dtype)
        q, k = y[0], y[1]
    if rope is not None:  # float32 tables (Perception Encoder): rotated in float32, as timm
        q, k = rotate(q, *rope).astype(qkv.dtype), rotate(k, *rope).astype(qkv.dtype)
    # Float32: the shared attention (an unfused head size, LW-DETR's 32, materialises float32 scores: medium 420 ->
    # 225 MB). Float16 keeps MLX's own unfused kernel (float16 scores, half the bytes): the padded fused one is closer
    # to float32 per call (max error 0.002 against 0.004-0.02), yet LW-DETR-M float16 then loses its golden's 0.91 box.
    sdpa = mlx_core.attention if q.dtype == mx.float32 else mx.fast.scaled_dot_product_attention
    out = sdpa(q, k, qkv[2], scale=d**-0.5, mask=mask)
    return out.transpose(0, 2, 1, 3).reshape(b, n, heads * d)


def block(
    p: dict[str, mx.array],
    i: int,
    x: mx.array,
    heads: int,
    eps: float,
    rope=None,
    act=None,
    mask=None,
    *,
    fused: bool = False,
) -> mx.array:
    """Pre-norm block `i` on tokens `[B, N, C]` (with `blocks.<i>.qk_norm.weight` / `.bias`: `attention`'s `norm`).

    `act`: the GELU MLP's activation (default `gelu`; CLIP's QuickGELU, SigLIP 2 giantopt's tanh GELU). A fused
    SwiGLU (`w12` / `w3`) may have `blocks.<i>.ffn_norm.weight` / `.bias`: a LayerNorm (the blocks' eps) before `w3`.
    Float32 tokens with float16 weights keep a float32 residual stream: the norms' outputs run the GEMMs in the
    weights' dtype. `fused`: the RoPE (`attention`'s) and the SwiGLU gate (`swiglu`) as one Metal pass each.
    """
    b = f"blocks.{i}."
    norm = (p[b + "qk_norm.weight"], p[b + "qk_norm.bias"]) if b + "qk_norm.weight" in p else None
    h = auto_layer_norm(x, p[b + "norm1.weight"], p[b + "norm1.bias"], eps).astype(p[b + "qkv.weight"].dtype)
    h = attention(mx.addmm(p[b + "qkv.bias"], h, p[b + "qkv.weight"]), heads, rope, norm, mask, fused=fused)
    x = x + mx.addmm(p[b + "proj.bias"], h, p[b + "proj.weight"])
    h = auto_layer_norm(x, p[b + "norm2.weight"], p[b + "norm2.bias"], eps).astype(p[b + "proj.weight"].dtype)
    if b + "w12.weight" in p:
        h = mx.addmm(p[b + "w12.bias"], h, p[b + "w12.weight"])
        if fused:
            h = swiglu(h)
        else:
            x1, x2 = mx.split(h, 2, axis=-1)
            h = x1 * mx.sigmoid(x1) * x2
        if b + "ffn_norm.weight" in p:  # EVA-02's SwiGLU: a LayerNorm before the output projection
            h = auto_layer_norm(h, p[b + "ffn_norm.weight"], p[b + "ffn_norm.bias"], eps)
        return x + mx.addmm(p[b + "w3.bias"], h, p[b + "w3.weight"])
    h = (act or gelu)(mx.addmm(p[b + "fc1.bias"], h, p[b + "fc1.weight"]))
    return x + mx.addmm(p[b + "fc2.bias"], h, p[b + "fc2.weight"])


def blocks(
    p: dict[str, mx.array],
    depth: int,
    heads: int,
    eps: float,
    t: mx.array,
    layers,
    rope=None,
    act=None,
    *,
    bounded: bool = False,
    mask=None,
    fused: bool = False,
):
    """All blocks on the embedded tokens `t`: `(tokens after the last block, [tokens at layers])`.

    Layer 0 = `t`, layer `i` = the output of block `i` (1-based, before the final norm), in ascending order.

    `bounded`: evaluate as it goes instead of building one lazy graph (so not inside `mx.compile`): each block is
    queued (`mx.async_eval`) and the one before it awaited. The GPU stays busy while the next block's graph is built,
    and only two blocks' activations are alive: one graph of all blocks allocates every block's temporaries before any
    is freed (ViT-L, 1370 tokens, float16, M1 Pro: 614 MB of transients and 284 ms; bounded 75 MB and 257 ms; at 257
    tokens the time is equal). `mx.compile` of the whole forward or of each block measured the same as no compile.
    `fused`: `block`'s.
    """
    hs = [t] if 0 in layers else []
    prev = None
    for i in range(depth):
        t = tap(f"blocks.{i}", block(p, i, t, heads, eps, rope, act, mask, fused=fused))
        if bounded:
            mx.async_eval(t)
            if prev is not None:
                mx.eval(prev)
            prev = t
        if i + 1 in layers:
            hs.append(t)
    return t, hs


class Stepped:
    """The blocks of `p` as one compiled block function, evaluated one in flight.

    Each block's weights are the function's arguments, so the blocks of one shape share one trace.
    The compile of a whole forward is the fastest at a few hundred tokens but holds every block's transients until its
    command buffer completes; `blocks(bounded=True)` bounds them but runs each block's ops uncompiled. Like this both:
    a block is queued (`mx.async_eval`) and the one before it awaited.
    """

    def __init__(
        self, p: dict[str, mx.array], depth: int, heads: int, eps: float, act=None, *, fused: bool = False
    ) -> None:
        """`p`: the flat parameters (`blocks.<i>.*` read), `act` / `fused`: `block`'s."""
        self.weights = []
        for i in range(depth):
            k = f"blocks.{i}."
            self.weights.append({"blocks.0." + n[len(k) :]: v for n, v in p.items() if n.startswith(k)})

        def run(x: mx.array, w: dict[str, mx.array], *rope: mx.array) -> mx.array:
            return block(w, 0, x, heads, eps, rope or None, act, fused=fused)

        self.fn = mx.compile(run)

    def __call__(self, t: mx.array, rope=None, layers=()) -> tuple[mx.array, list[mx.array]]:
        """`blocks(...)` on the embedded tokens `t`: the tokens after the last block and those at `layers`."""
        hs = [t] if 0 in layers else []
        prev = None
        for i, w in enumerate(self.weights):
            t = self.fn(t, w, *(rope or ()))
            mx.async_eval(t)
            if prev is not None:
                mx.eval(prev)
            prev = t
            if i + 1 in layers:
                hs.append(t)
        return t, hs


def _putter(out: dict[str, mx.array], dtype: mx.Dtype | None) -> Callable[[str, np.ndarray], None]:
    """`put(name, value)`: `value` as a float32 array into `out`, or cast to `dtype` and evaluated one by one.

    Cast as it goes, only the run-dtype copy accumulates (a lazy cast keeps its float32 source until the dict is
    evaluated: the DINOv2-L probe held 1.2 GB of float32 beside its 0.6 GB of float16).
    """

    def put(k: str, v: np.ndarray) -> None:
        a = mx.array(np.ascontiguousarray(v, dtype=np.float32))
        if dtype is not None and dtype != mx.float32:
            a = a.astype(dtype)
            mx.eval(a)
        out[k] = a

    return put


def transformer_params(state: dict[str, torch.Tensor], dtype: mx.Dtype | None = None) -> dict[str, mx.array]:
    """Convert timm or DINO transformer blocks, folding LayerScale where the checkpoint has it (`dtype`: `_putter`)."""
    out: dict[str, mx.array] = {}

    def take(k: str) -> np.ndarray:
        return np32(state.pop(k))

    put = _putter(out, dtype)

    depth = 1 + max(int(k.split(".")[1]) for k in state if k.startswith("blocks."))
    for i in range(depth):
        b = f"blocks.{i}."
        for n in ("norm1", "norm2"):
            put(f"{b}{n}.weight", take(f"{b}{n}.weight"))
            put(f"{b}{n}.bias", take(f"{b}{n}.bias"))
        g1, g2 = (take(f"{b}ls1.gamma"), take(f"{b}ls2.gamma")) if f"{b}ls1.gamma" in state else (1.0, 1.0)
        put(f"{b}qkv.weight", take(f"{b}attn.qkv.weight").T)
        put(f"{b}qkv.bias", take(f"{b}attn.qkv.bias"))
        put(f"{b}proj.weight", take(f"{b}attn.proj.weight").T * g1)
        put(f"{b}proj.bias", take(f"{b}attn.proj.bias") * g1)
        first, last = ("w12", "w3") if f"{b}mlp.w12.weight" in state else ("fc1", "fc2")  # ViT-g: fused SwiGLU
        put(f"{b}{first}.weight", take(f"{b}mlp.{first}.weight").T)
        put(f"{b}{first}.bias", take(f"{b}mlp.{first}.bias"))
        put(f"{b}{last}.weight", take(f"{b}mlp.{last}.weight").T * g2)
        put(f"{b}{last}.bias", take(f"{b}mlp.{last}.bias") * g2)
    return out


def dinov2_params(state: dict[str, Any], patch: int, dtype: mx.Dtype | None = None) -> dict[str, mx.array]:
    """DINOv2 checkpoint tensors (hub names) -> the float32 arrays of this layout, plus the embedding's.

    Exact in real arithmetic (float64, stored float32): LayerScale folded, the patch convolution as
    `patch.weight` `[patch * patch * 3, C]` / `patch.bias`, `pos.cls` (cls token + its position) and `pos.grid`
    (the patch positions), `registers` if the checkpoint has them, `norm.*`. Takes its keys out of `state` as it
    goes: ViT-g is 4.4 GB, and two float32 copies plus float64 temporaries would not fit.

    Layout changes require new cache versions in the DINOv2, TIPSv2 and Depth Anything V2 ports. `dtype`: the arrays
    in that dtype instead, cast one by one (`_putter`).
    """
    out: dict[str, mx.array] = {}

    def take(k: str) -> np.ndarray:
        return np32(state.pop(k))

    put = _putter(out, dtype)

    put("patch.weight", take("patch_embed.proj.weight").transpose(2, 3, 1, 0).reshape(patch * patch * 3, -1))
    put("patch.bias", take("patch_embed.proj.bias"))
    pos = take("pos_embed")[0]
    put("pos.cls", pos[:1] + take("cls_token")[0])
    put("pos.grid", pos[1:])
    if "register_tokens" in state:
        put("registers", take("register_tokens")[0])
    out.update(transformer_params(state, dtype))
    put("norm.weight", take("norm.weight"))
    put("norm.bias", take("norm.bias"))
    return out


class DinoLinearProbe:
    """A pretrained DINOv2 ViT and linear probe in MLX, for image or patch classification."""

    def __init__(self, vit, weight, bias, dtype, *, image_logits: bool) -> None:
        """Use the built backbone's position table (already resampled for timm's fixed evaluation crop)."""
        self.patch = vit.patch_embed.proj.kernel_size[0]
        self.pos = vit.pos_embed.detach()[:, 1:].float()
        self.offset = getattr(vit, "interpolate_offset", 0.0)
        self.dtype = getattr(mx, dtype)
        p = dinov2_params(vit.state_dict(), self.patch, self.dtype)
        del p["pos.grid"]
        depth, heads, eps = depth_of(p), vit.blocks[0].attn.num_heads, vit.norm.eps
        w, b = to_mx(weight.T).astype(self.dtype), to_mx(bias).astype(self.dtype)
        mx.eval(p, w, b)

        patch, run_dtype = self.patch, self.dtype

        def forward(x, table) -> mx.array:
            t = patches(x.astype(run_dtype), patch) @ p["patch.weight"] + (table + p["patch.bias"])
            cls = mx.broadcast_to(p["pos.cls"], (x.shape[0], 1, t.shape[-1]))
            t, _ = blocks(p, depth, heads, eps, mx.concatenate([cls, t], axis=1), (), bounded=True)
            t = auto_layer_norm(t, p["norm.weight"], p["norm.bias"], eps)
            tokens = t[:, 1:]
            if image_logits:
                pooled = mx.mean(tokens.astype(mx.float32), axis=1).astype(run_dtype)
                tokens = mx.concatenate([t[:, 0], pooled], axis=-1)
            return mx.addmm(b, tokens, w)

        self.forward = forward  # evaluated block by block (`blocks`), not one compiled graph

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        """Normalised, patch-aligned NCHW image to logits over images or patch tokens."""
        return to_torch(self.logits(image))

    def logits(self, image: torch.Tensor) -> mx.array:
        """`__call__`, the logits left on MLX (lazy, in the run dtype)."""
        h, w = image.shape[-2] // self.patch, image.shape[-1] // self.patch
        side = math.isqrt(self.pos.shape[1])
        table = self.pos
        if (h, w) != (side, side):
            table = (
                F.interpolate(
                    table.reshape(1, side, side, -1).permute(0, 3, 1, 2),
                    scale_factor=((h + self.offset) / side, (w + self.offset) / side),
                    mode="bicubic",
                    align_corners=False,
                )
                .permute(0, 2, 3, 1)
                .reshape(1, h * w, -1)
            )
        return self.forward(to_mx(image), to_mx(table).astype(self.dtype))


EPS = 1e-6  # LayerNorm
PATCH = 14
TABLES = 8  # position tables kept (one per grid size, least recently used dropped)


def _embed(p: dict[str, mx.array], x: mx.array, table: mx.array) -> mx.array:
    """`[B, 3, H, W]` -> tokens `[B, 1 + R + N, C]` in the weights' dtype (`table`: `Engine.table`, already cast)."""
    t = patches(x.astype(table.dtype), PATCH) @ p["patch.weight"] + table[1:]
    prefix = table[:1] if "registers" not in p else mx.concatenate([table[:1], p["registers"]])
    return mx.concatenate([mx.broadcast_to(prefix, (x.shape[0], *prefix.shape)), t], axis=1)


def dinov2_layers(
    p: dict[str, mx.array], heads: int, x: mx.array, table: mx.array, layers: tuple[int, ...], norm_eps: float = 1e-6
) -> list[mx.array]:
    """Normalised `[B, 3, H, W]` -> the tokens `[B, 1 + R + N, C]` after the blocks `layers`, each through the norm.

    DINOv2's `get_intermediate_layers(norm=True)` with 1-based, ascending `layers` (the blocks after the last one do
    not run); `table`: `dinov2_table` in the weights' dtype; `norm_eps`: the final norm's (`EPS`, DINOv2's;
    Depth Anything 3 builds that one with torch's default). Lazy, in that dtype: for a port that writes its head in
    MLX operations too (Depth Anything V2, MoGe).
    """
    _, hs = blocks(p, max(layers), heads, EPS, _embed(p, x, table), layers)
    return [auto_layer_norm(h, p["norm.weight"], p["norm.bias"], norm_eps) for h in hs]


def dinov2_table(
    cls, grid, bias, h0: int, w0: int, offset: float = 0.1, *, antialias: bool = False, mode: str = "bicubic"
):
    """The embedding table `[1 + h0 * w0, C]` of an `h0 x w0` patch grid (float32): what `_embed` adds.

    Row 0 = `cls` (`pos.cls`: class token + its position), the rest = the patch positions `grid` (`pos.grid`, a square
    table) + the patch embedding's `bias`. Another grid size is DINOv2's `interpolate_pos_encoding`: bicubic by scale
    factors, with its `interpolate_offset`. Torch tensors in, a tensor out; NumPy arrays in, an array out (the same
    values: `mlx_resize.bicubic_host`, without torch).
    """
    side = math.isqrt(grid.shape[0])
    if isinstance(grid, np.ndarray):
        if (h0, w0) != (side, side):
            from fastforks.shared import mlx_resize  # noqa: PLC0415 - Metal kernels: at first use

            g = np.ascontiguousarray(grid.reshape(1, side, side, -1).transpose(0, 3, 1, 2))
            if antialias:  # the register variants (bicubic) and TIPSv2 (bilinear): to the grid size, antialiased
                g = mlx_resize.antialias_host(g, (h0, w0), mode)  # ty: ignore[invalid-argument-type]
            else:
                g = mlx_resize.bicubic_host(g, (h0, w0), ((h0 + offset) / side, (w0 + offset) / side))
            grid = g[0].transpose(1, 2, 0).reshape(h0 * w0, -1)
        return np.concatenate([cls, grid + bias])
    if (h0, w0) != (side, side):
        g = grid.reshape(1, side, side, -1).permute(0, 3, 1, 2)
        g = F.interpolate(g, scale_factor=((h0 + offset) / side, (w0 + offset) / side), mode="bicubic")
        grid = g[0].permute(1, 2, 0).reshape(h0 * w0, -1)
    return torch.cat([cls, grid + bias])


def _feature_forward(
    p: dict[str, mx.array], depth: int, heads: int, layers: tuple[int, ...], x: mx.array, table: mx.array
) -> tuple[mx.array, ...]:
    """Normalised `[B, 3, H, W]` -> float32 `(last_hidden_state [B, N, C], *hidden states at layers)`."""
    t, hs = blocks(p, depth, heads, EPS, _embed(p, x, table), layers, bounded=True)
    last = auto_layer_norm(t, p["norm.weight"], p["norm.bias"], EPS)
    return tuple(a.astype(mx.float32) for a in (last, *hs))


DINO_FP32 = ("pos.cls", "pos.grid", "patch.bias")  # `DinoFeatureEngine`'s float32 torch tensors (cache them so)


class DinoFeatureEngine:
    """The MLX network of one loaded model: converted weights, position tables and the forward (block by block).

    Attributes:
        hidden_size: Channels of every token.
        depth: Number of blocks.
        registers: Number of register tokens.
    """

    def __init__(
        self,
        p32: dict[str, mx.array],
        dtype: str,
        heads: int,
        interpolate: Callable[[torch.Tensor, int, int], torch.Tensor],
    ) -> None:
        """Use the checkpoint's DINOv2 parameters and the family's position interpolation."""
        self.dtype = getattr(mx, dtype)
        self.interpolate = interpolate
        host = {k: torch.from_numpy(np.array(p32.pop(k))) for k in DINO_FP32}
        self.pos = torch.cat([host["pos.cls"], host["pos.grid"]])[None]  # fp32 prefix and patch positions
        self.bias = host["patch.bias"]
        self.p = {}
        for k in list(p32):  # one by one: a lazy cast keeps its float32 source until it is evaluated
            self.p[k] = p32.pop(k).astype(self.dtype)
            mx.eval(self.p[k])
        self.heads = heads
        self.depth = depth_of(self.p)
        self.hidden_size = int(self.p["norm.weight"].shape[0])
        self.registers = self.p["registers"].shape[0] if "registers" in self.p else 0
        self.tables: OrderedDict[tuple[int, int], mx.array] = OrderedDict()

    def table(self, h0: int, w0: int) -> mx.array:
        """`[1 + h0 * w0, C]` in the run dtype: row 0 = cls token + its position, the rest = positions + patch bias."""
        key = (h0, w0)
        if key not in self.tables:
            t = self.interpolate(self.pos, h0, w0)[0].clone()  # fp32, the torch runners' interpolation
            t[1:] += self.bias
            table = to_mx(t).astype(self.dtype)
            mx.eval(table)
            self.tables[key] = table
            while len(self.tables) > TABLES:
                self.tables.popitem(last=False)
        self.tables.move_to_end(key)
        return self.tables[key]

    def __call__(self, image: torch.Tensor, layers: tuple[int, ...]) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Normalised `[B, 3, H, W]` CPU tensor -> float32 CPU `(last_hidden_state, hidden states at layers)`."""
        table = self.table(image.shape[2] // PATCH, image.shape[3] // PATCH)
        out = _feature_forward(self.p, self.depth, self.heads, tuple(layers), to_mx(image), table)
        mx.eval(*out)
        last, *hs = (torch.from_numpy(np.array(a)) for a in out)
        return last, hs


class DinoEngine:
    """DINOv2 features on NumPy arrays (no torch): converted weights, position tables and the forward.

    Attributes:
        hidden_size: Channels of every token.
        depth: Number of blocks.
        registers: Number of register tokens.
    """

    def __init__(
        self, p32: dict[str, mx.array], dtype: str, heads: int, offset: float, *, antialias: bool, mode: str = "bicubic"
    ) -> None:
        """Use the checkpoint's DINOv2 parameters (`DINO_FP32` ones float32) and the position interpolation."""
        self.dtype = getattr(mx, dtype)
        self.offset, self.antialias, self.mode = offset, antialias, mode
        self.host = {k: np.array(p32.pop(k)) for k in DINO_FP32}
        self.p = {}
        for k in list(p32):  # one by one: a lazy cast keeps its float32 source until it is evaluated
            self.p[k] = p32.pop(k).astype(self.dtype)
            mx.eval(self.p[k])
        self.heads = heads
        self.depth = depth_of(self.p)
        self.hidden_size = int(self.p["norm.weight"].shape[0])
        self.registers = self.p["registers"].shape[0] if "registers" in self.p else 0
        self.tables: OrderedDict[tuple[int, int], mx.array] = OrderedDict()

    def table(self, h0: int, w0: int) -> mx.array:
        """`[1 + h0 * w0, C]` in the run dtype: row 0 = cls token + its position, the rest = positions + patch bias."""
        key = (h0, w0)
        if key not in self.tables:
            h = self.host
            t = dinov2_table(
                h["pos.cls"],
                h["pos.grid"],
                h["patch.bias"],
                h0,
                w0,
                self.offset,
                antialias=self.antialias,
                mode=self.mode,
            )
            table = mx.array(t).astype(self.dtype)
            mx.eval(table)
            self.tables[key] = table
            while len(self.tables) > TABLES:
                self.tables.popitem(last=False)
        self.tables.move_to_end(key)
        return self.tables[key]

    def __call__(self, image: np.ndarray, layers: tuple[int, ...]) -> tuple[np.ndarray, list[np.ndarray]]:
        """Normalised `[B, 3, H, W]` float32 array -> float32 `(last_hidden_state, hidden states at layers)`."""
        table = self.table(image.shape[2] // PATCH, image.shape[3] // PATCH)
        out = _feature_forward(self.p, self.depth, self.heads, tuple(layers), mx.array(image), table)
        mx.eval(*out)
        last, *hs = (np.array(a) for a in out)
        return last, hs
