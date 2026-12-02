"""MobileSAM's TinyViT image encoder in MLX (channels last), written out.

The exported-graph translation this replaces took about 1 s of the first call (export, translation, segment tuning).
Written out, the first call is the trace and the shader builds only.

- Every `Conv2d_BN` is folded in numpy (float64, `derived`: a load from the conversion cache never reads weight values)
  and runs as one GEMM (pointwise), `graph_mlx`'s depthwise kernel, or `mx.conv2d`.
- The window attention is `_core.mlx.attention` with the learned relative-position bias as its additive mask (gathered
  once, in numpy, at the first build).
- The GELUs compute in float32 (`mlx_vit.gelu`), the neck's two convolutions in `neck_dtype`, its last `LayerNorm2d` in
  float32. The neck's float32 island (`model.py` `NECK`), ablated in float16 on 4 images x 3 prompt kinds at 251 x 333
  against the float32 arm: float32 neck pred_masks mean |diff| 0.00029 of the largest magnitude (max 0.00057), iou
  max 0.0010; float16 neck 0.00035 (0.00070), iou max 0.0044. The island costs 3.5 ms of a 49 ms encoder (1024^2,
  float16, M-series), kept for the ranking scores of the multimask outputs.
- Every `LayerNorm` over 128-320 channels runs `graph_mlx`'s row kernel (`ops.row_layer_norm`, one simdgroup per row):
  `mx.fast.layer_norm` is several times slower at these widths, and it was the whole gap to the exported graph.
- Measured at 1024^2 (M-series): `mx.compile` vs eager 49.4 vs 50.3 ms (same peak), `graph_mlx`'s depthwise kernel vs
  `mx.conv2d(groups=C)` 49.4 vs 51.4 ms (both kept).
- The encoder runs as three evaluated parts (the convolutional stage, the rest of the trunk, the neck): MLX frees a
  buffer only when its command buffer completes, so one lazy graph holds every stage's transients at once. float16:
  209 -> 174 MB at equal time. More cuts inside the stages (every 2nd / 3rd op, `mx.async_eval`) trade 3-50% time for
  15-50% of the float16 peak; float32 stays at 300-350 MB with the convolutional stage (336 MB compiled) as its floor,
  so the three parts are the kept layout.
"""

# ruff: noqa: ANN401 - the vendored torch modules

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import attention, mx, to_mx
from fastforks.kernels.graph_mlx import ops
from fastforks.shared.mlx_sam_heads import arr, derived, linear
from fastforks.shared.mlx_vit import gelu

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch

__all__ = ["MlxEncoder"]


def _norm(norm: Any, dtype: mx.Dtype) -> Callable[[mx.array], mx.array]:
    """A `LayerNorm` over the last axis: `graph_mlx`'s row kernel (one simdgroup per row) up to its width limit.

    `mx.fast.layer_norm` is several times slower at the widths of the encoder (128-320 channels, 4k-65k rows).
    """
    g, b, eps = arr(norm.weight, dtype), arr(norm.bias, dtype), float(norm.eps)

    def run(x: mx.array) -> mx.array:
        return ops.row_layer_norm(x, g, b, eps) if x.shape[-1] <= ops.ROW_LN_MAX else mx.fast.layer_norm(x, g, b, eps)

    return run


def _fold(m: Any) -> Callable[[], tuple[np.ndarray, np.ndarray]]:
    """The folded `(weight [O, I, kh, kw], bias [O])` of a `Conv2d_BN` in float64 numpy, computed on first use."""
    done: list[tuple[np.ndarray, np.ndarray]] = []

    def values() -> tuple[np.ndarray, np.ndarray]:
        if not done:
            c, bn = m.c, m.bn
            v = {k: t.detach().double().cpu().numpy() for k, t in (("w", c.weight), ("g", bn.weight), ("b", bn.bias))}
            mean, var = bn.running_mean.detach().double().cpu().numpy(), bn.running_var.detach().double().cpu().numpy()
            scale = v["g"] / np.sqrt(var + bn.eps)
            done.append((v["w"] * scale[:, None, None, None], v["b"] - mean * scale))
        return done[0]

    return values


def _cn(m: Any, dtype: mx.Dtype) -> Callable[[mx.array], mx.array]:
    """A `Conv2d_BN` (BatchNorm folded) on `[B, H, W, C]`."""
    c = m.c
    o, i, kh, kw = (int(n) for n in c.weight.shape)
    stride = (int(c.stride[0]), int(c.stride[1]))
    pad = (int(c.padding[0]), int(c.padding[1]))
    values = _fold(m)
    bias = derived((o,), lambda: values()[1], dtype)
    if (kh, kw) == (1, 1) and stride == (1, 1) and pad == (0, 0) and c.groups == 1:
        w = derived((i, o), lambda: values()[0][:, :, 0, 0].T, dtype)  # [in, out]: the GEMM's operand as it is
        return lambda x: mx.addmm(bias, x, w)
    if c.groups == o and i == 1 and o % 4 == 0 and kh * kw > 1:
        taps = derived((kh, kw, o), lambda: values()[0][:, 0].transpose(1, 2, 0), dtype)
        return lambda x: ops.depthwise(x, taps, bias, stride, pad, (1, 1))
    if c.groups != 1:
        msg = "TinyViT on MLX: a grouped convolution that is not depthwise"
        raise NotImplementedError(msg)
    w = derived((o, kh, kw, i), lambda: values()[0].transpose(0, 2, 3, 1), dtype)
    return lambda x: mx.conv2d(x, w, stride=stride, padding=pad) + bias


def _mbconv(blk: Any, dtype: mx.Dtype) -> Callable[[mx.array], mx.array]:
    """`MBConv`: 1x1, depthwise 3x3, 1x1 (GELU between), the shortcut, GELU."""
    c1, c2, c3 = (_cn(m, dtype) for m in (blk.conv1, blk.conv2, blk.conv3))
    return lambda x: gelu(x + c3(gelu(c2(gelu(c1(x))))))


def _merge(pm: Any, dtype: mx.Dtype) -> Callable[[mx.array], mx.array]:
    """`PatchMerging`: 1x1, depthwise 3x3 (stride 2, or 1 for the widest stage), 1x1, GELU between."""
    c1, c2, c3 = (_cn(m, dtype) for m in (pm.conv1, pm.conv2, pm.conv3))
    return lambda x: c3(gelu(c2(gelu(c1(x)))))


def _attention(attn: Any, window: int, dtype: mx.Dtype) -> Callable[[mx.array], mx.array]:
    """Window attention on `[windows, N, C]` tokens: LayerNorm, qkv, attention with the position bias, proj."""
    heads, kd = int(attn.num_heads), int(attn.key_dim)
    n = window * window
    if int(attn.d) != kd or tuple(attn.attention_bias_idxs.shape) != (n, n):
        msg = "TinyViT on MLX: an attention whose value width or resolution differs from the key width / window"
        raise NotImplementedError(msg)
    norm, qkv, proj = _norm(attn.norm, dtype), linear(attn.qkv, dtype), linear(attn.proj, dtype)

    def gather() -> np.ndarray:
        table = attn.attention_biases.detach().double().cpu().numpy()
        return table[:, attn.attention_bias_idxs.cpu().numpy()]

    bias = derived((heads, n, n), gather, dtype)  # [heads, N, N]: broadcast over the windows
    scale = kd**-0.5

    def run(x: mx.array) -> mx.array:
        b, t, _ = x.shape
        y = qkv(norm(x)).reshape(b, t, heads, 3 * kd).transpose(0, 2, 1, 3)
        o = attention(y[..., :kd], y[..., kd : 2 * kd], y[..., 2 * kd :], scale=scale, mask=bias)
        return proj(o.transpose(0, 2, 1, 3).reshape(b, t, heads * kd))

    return run


def _block(blk: Any, dtype: mx.Dtype) -> Callable[[mx.array], mx.array]:
    """`TinyViTBlock` on `[B, H, W, C]`: window attention, residual, depthwise conv, MLP with residual."""
    ws = int(blk.window_size)
    attn = _attention(blk.attn, ws, dtype)
    local = _cn(blk.local_conv, dtype)
    norm, fc1, fc2 = _norm(blk.mlp.norm, dtype), linear(blk.mlp.fc1, dtype), linear(blk.mlp.fc2, dtype)

    def run(x: mx.array) -> mx.array:
        b, h, w, c = x.shape
        pb, pr = -h % ws, -w % ws
        y = mx.pad(x, [(0, 0), (0, pb), (0, pr), (0, 0)]) if pb or pr else x
        nh, nw = (h + pb) // ws, (w + pr) // ws
        y = y.reshape(b, nh, ws, nw, ws, c).transpose(0, 1, 3, 2, 4, 5).reshape(b * nh * nw, ws * ws, c)
        y = attn(y)
        y = y.reshape(b, nh, nw, ws, ws, c).transpose(0, 1, 3, 2, 4, 5).reshape(b, nh * ws, nw * ws, c)
        x = local(x + (y[:, :h, :w] if pb or pr else y))
        return x + fc2(gelu(fc1(norm(x))))

    return run


class MlxEncoder:
    """`TinyViT`'s forward on MLX: `[B, 3, H, W]` normalised images -> the image embedding `[B, H/16, W/16, 256]`."""

    def __init__(self, enc: Any, dtype: mx.Dtype, *, neck_dtype: mx.Dtype | None = None, compile_: bool = True) -> None:
        """Build from the upstream `TinyViT` `enc`: its weights read through `derived` / `arr` (cache-ready).

        `neck_dtype`: the neck's two convolutions (default: `dtype`). `compile_`: `mx.compile`d parts.
        """
        self.dtype = dtype
        nd = neck_dtype or dtype
        first, *rest = enc.layers
        seq = enc.patch_embed.seq
        ops_: list[Callable[[mx.array], mx.array]] = [_cn(seq[0], dtype), gelu, _cn(seq[2], dtype)]
        ops_ += [_mbconv(b, dtype) for b in first.blocks]
        cut = len(ops_)  # the end of the convolutional stage
        ops_.append(_merge(first.downsample, dtype))
        for layer in rest:
            ops_ += [_block(b, dtype) for b in layer.blocks]
            if layer.downsample is not None:
                ops_.append(_merge(layer.downsample, dtype))
        self.trunk = ops_
        conv1, norm1, conv2, norm2 = enc.neck
        w1 = arr(conv1.weight[:, :, 0, 0].T, nd)  # [320, 256]
        w2 = arr(conv2.weight.permute(0, 2, 3, 1), nd)
        self.neck_norm = _norm(norm1, nd)
        self.out_norm = _norm(norm2, mx.float32)
        self.w1, self.w2, self.nd = w1, w2, nd
        self.pad = (int(conv2.padding[0]), int(conv2.padding[1]))
        first_ops, later_ops = ops_[:cut], ops_[cut:]
        # three parts evaluated one after the other (the convolutional stage, the rest of the trunk, the neck): MLX
        # frees a buffer only when its command buffer completes, so one lazy graph holds every stage's transients at
        # once (float16, 1024^2: 209 -> 174 MB for the same time; an evaluation inside the stages costs time)
        parts = [self._run(first_ops, cast_in=True), self._run(later_ops), self._neck]
        self.parts = [mx.compile(f) for f in parts] if compile_ else parts

    def _run(
        self, ops_: list[Callable[[mx.array], mx.array]], *, cast_in: bool = False
    ) -> Callable[[mx.array], mx.array]:
        def run(x: mx.array) -> mx.array:
            x = x.astype(self.dtype) if cast_in else x
            for op in ops_:
                x = op(x)
            return x

        return run

    def _neck(self, x: mx.array) -> mx.array:
        x = x.astype(self.nd)
        x = mx.conv2d(self.neck_norm(x @ self.w1), self.w2, padding=self.pad)
        return self.out_norm(x.astype(mx.float32))

    def forward(self, x: mx.array) -> mx.array:
        """`[B, H, W, 3]` -> `[B, H/16, W/16, 256]` float32 (lazy: the last part is not evaluated)."""
        for part in self.parts[:-1]:
            x = part(x)
            mx.eval(x)
        return self.parts[-1](x)

    def __call__(self, image: torch.Tensor) -> mx.array:
        """`[B, 3, H, W]` float32 (prepared: resized, normalised, padded) -> `[B, H/16, W/16, 256]` float32."""
        return self.forward(to_mx(image.permute(0, 2, 3, 1)))
