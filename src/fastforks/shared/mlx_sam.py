"""SAM's image encoder (ViTDet backbone with decomposed relative positions) written in MLX, channels last.

Shared by SAM and SAM-HQ (`MlxSamEncoder(enc, dtype, hq=...)`). Written out instead of replayed from an exported
graph: the export, translation and segment tuning were most of the first call (2.3 s on an M1 Pro). The builders read
the upstream modules' weights through `mlx_sam_heads.arr` / `derived`, so a load replays them from the conversion
cache (no checkpoint and no PyTorch network on a hit); the relative-position tables, which depend on the weights'
values, are computed in numpy by `derived` (upstream's `get_rel_pos` gather, with its linear interpolation of a table
of another length).

- Attention is MLX's fused `scaled_dot_product_attention` at the head dim (64 / 80) with upstream's bias
  `rel_h[q, kh] + rel_w[q, kw]` as a dense additive mask in the activation dtype (as upstream adds it). A global block
  (64 x 64 tokens) builds that mask in query-row chunks of at most `MASK_BYTES`, each compiled (the mask fused into
  the attention input) and evaluated before the next (a lazy graph, even with `mx.depends`, builds every chunk's mask
  before any is consumed: 396 MB against 126 MB in one float16 block), so its N x N matrix is never resident at once.
- A windowed block is one compiled function, a global block eager around its compiled chunks; the encoder evaluates
  after every block, which bounds the transient peak (the whole-encoder graph peaked 1.21x above the exported one's).
- Windowed blocks partition the normalised map, zero-padded to whole 14 x 14 windows (the padded tokens are keys,
  as upstream's).
- LayerNorm is `mx.fast.layer_norm` (float32 statistics), the MLP's exact GELU `mlx_vit.gelu` (float32 inside); the
  neck's LayerNorm2d is the same LayerNorm over channels. The embedding (and SAM-HQ's feature) is returned in float32.
- SAM-HQ: the first global block's output and `MaskDecoderHQ`'s two 2 x 2 / stride-2 transposed-conv stacks
  (`embedding_encoder(embedding) + compress_vit_feat(early)`), in float32: each transposed conv is one matmul to the
  four output pixels per input pixel.
- Float32 islands, ablated in float16 against the float32 hand arm (SAM ViT-B / HQ-SAM ViT-B, 4 images x 3 prompt
  kinds at 251 x 333, mean |diff| of `pred_masks` over its largest magnitude; encoder at 1024 x 1024: 299 ms, peak
  1100 MB, every variant within 1.5 ms): the neck's two convolutions in float32 halve the error (SAM 0.00041 ->
  0.00020, HQ-SAM 0.00046 -> 0.00031; +1.4 ms), so runners ask for it (`neck_dtype`); the GELU in float16 (SAM 0.00046,
  HQ-SAM 0.00044) and the HQ stacks in float16 (0.00046) do not change the error measurably and cost or save no
  time: they stay float32 (the shared GELU; the stacks' output is the mask decoder's float32 input).
"""

# ruff: noqa: ANN401 - the upstream encoder's torch modules

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.mlx import mx
from fastforks.shared.mlx_sam_heads import arr, derived, layer_norm, linear
from fastforks.shared.mlx_vit import gelu

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["MlxSamEncoder"]

MASK_BYTES = 64 << 20  # bound of one global block's mask chunk; the result does not depend on it
FUSED_DIMS = (64, 80, 128)  # head dims MLX's attention runs fused (SAM: 64 for B / L, 80 for H)


def _rel_table(param: Any, side: int) -> np.ndarray:
    """Upstream `get_rel_pos(side, side, param)` in numpy: `[side, side, C]`, `param[q - k + side - 1]` at `[q, k]`."""
    table = param.detach().double().cpu().numpy()
    n, length = 2 * side - 1, table.shape[0]
    if length != n:  # F.interpolate(mode="linear", align_corners=False)
        src = np.maximum((np.arange(n) + 0.5) * length / n - 0.5, 0.0)
        lo = np.minimum(np.floor(src).astype(np.int64), length - 1)
        hi = np.minimum(lo + 1, length - 1)
        frac = (src - lo)[:, None]
        table = table[lo] * (1.0 - frac) + table[hi] * frac
    q = np.arange(side)
    return table[(q[:, None] - q[None, :]) + side - 1].astype(np.float32)


def _rel(q: mx.array, rh: mx.array, rw: mx.array) -> tuple[mx.array, mx.array]:
    """Queries `[B, h, w, heads, d]` -> `rel_h [B, heads, h, w, kh]`, `rel_w [B, heads, h, w, kw]`."""
    b, h, w, n, d = q.shape
    qh = q.transpose(1, 0, 2, 3, 4).reshape(h, b * w * n, d)
    rel_h = (qh @ rh.transpose(0, 2, 1)).reshape(h, b, w, n, -1).transpose(1, 3, 0, 2, 4)
    qw = q.transpose(2, 0, 1, 3, 4).reshape(w, b * h * n, d)
    rel_w = (qw @ rw.transpose(0, 2, 1)).reshape(w, b, h, n, -1).transpose(1, 3, 2, 0, 4)
    return rel_h, rel_w


def _sdpa(q: mx.array, k: mx.array, v: mx.array, mask: mx.array, scale: float) -> mx.array:
    """Fused attention `[B, heads, L, d]`; an unfused head dim is zero-padded to the next fused one (same scores)."""
    d = q.shape[-1]
    if d in FUSED_DIMS or d > FUSED_DIMS[-1]:
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
    pad = [(0, 0)] * 3 + [(0, next(f for f in FUSED_DIMS if f > d) - d)]
    out = mx.fast.scaled_dot_product_attention(mx.pad(q, pad), mx.pad(k, pad), mx.pad(v, pad), scale=scale, mask=mask)
    return out[..., :d]


def _attention(attn: Any, side: int, dtype: mx.Dtype) -> Callable[[mx.array], mx.array]:
    """Upstream `Attention.forward` with relative positions: `[B, h, w, C]` -> `[B, h, w, C]`.

    `side`: the window (the whole token map for a global block) the relative-position tables are gathered for.
    """
    qkv, proj = linear(attn.qkv, dtype), linear(attn.proj, dtype)
    heads = attn.num_heads
    shape = (side, side, int(attn.rel_pos_h.shape[1]))
    rh = derived(shape, lambda: _rel_table(attn.rel_pos_h, side), dtype)
    rw = derived(shape, lambda: _rel_table(attn.rel_pos_w, side), dtype)
    item = 2 if dtype == mx.float16 else 4

    @mx.compile
    def chunk(q: mx.array, k: mx.array, v: mx.array, rel_h: mx.array, rel_w: mx.array) -> mx.array:
        """Attention of a band of query rows: the bias mask is built (and fused away from memory) per band."""
        b, n = rel_h.shape[0], k.shape[2]
        mask = (rel_h[..., None] + rel_w[:, :, :, :, None, :]).reshape(b, rel_h.shape[1], -1, n)
        return _sdpa(q, k, v, mask, q.shape[-1] ** -0.5)

    def apply(x: mx.array) -> mx.array:
        b, h, w, c = x.shape
        d, n = c // heads, h * w
        t = qkv(x).reshape(b, h, w, 3, heads, d)
        q, k, v = t[..., 0, :, :], t[..., 1, :, :], t[..., 2, :, :]
        rel_h, rel_w = _rel(q, rh, rw)
        q, k, v = (a.reshape(b, n, heads, d).transpose(0, 2, 1, 3) for a in (q, k, v))
        rows = max(1, min(h, MASK_BYTES // (b * heads * w * n * item)))
        outs: list[mx.array] = []
        for r in range(0, h, rows):
            outs.append(
                chunk(q[:, :, r * w : (r + rows) * w], k, v, rel_h[:, :, r : r + rows], rel_w[:, :, r : r + rows])
            )
            if rows < h:
                mx.eval(outs[-1])  # a lazy graph would build every chunk's mask at once; `depends` does not order them
        o = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=2)
        return proj(o.transpose(0, 2, 1, 3).reshape(b, h, w, c))

    return apply


def _windowed(attend: Callable[[mx.array], mx.array], ws: int) -> Callable[[mx.array], mx.array]:
    """Attention within zero-padded `ws x ws` windows (upstream `window_partition` / `window_unpartition`)."""

    def apply(x: mx.array) -> mx.array:
        b, h, w, c = x.shape
        ph, pw = -h % ws, -w % ws
        if ph or pw:
            x = mx.pad(x, [(0, 0), (0, ph), (0, pw), (0, 0)])
        nh, nw = (h + ph) // ws, (w + pw) // ws
        x = x.reshape(b, nh, ws, nw, ws, c).transpose(0, 1, 3, 2, 4, 5).reshape(-1, ws, ws, c)
        y = attend(x).reshape(b, nh, nw, ws, ws, c).transpose(0, 1, 3, 2, 4, 5).reshape(b, h + ph, w + pw, c)
        return y[:, :h, :w] if ph or pw else y

    return apply


def _block(blk: Any, tokens: int, dtype: mx.Dtype) -> Callable[[mx.array], mx.array]:
    norm1, norm2 = layer_norm(blk.norm1, dtype), layer_norm(blk.norm2, dtype)
    ws = int(blk.window_size)
    attend = _attention(blk.attn, ws or tokens, dtype)
    if ws > 0:
        attend = _windowed(attend, ws)
    lin1, lin2 = linear(blk.mlp.lin1, dtype), linear(blk.mlp.lin2, dtype)

    def apply(x: mx.array) -> mx.array:
        x = x + attend(norm1(x))
        return x + lin2(gelu(lin1(norm2(x))))

    return mx.compile(apply) if ws > 0 else apply


def _conv_t2(layer: Any) -> Callable[[mx.array], mx.array]:
    """`ConvTranspose2d(kernel 2, stride 2)` in float32: `[B, h, w, C]` -> `[B, 2h, 2w, O]`."""
    cin, o = layer.weight.shape[:2]
    w = arr(layer.weight.permute(0, 2, 3, 1).reshape(cin, 4 * o))  # [C, (a, b, O)]
    bias = arr(layer.bias)

    def apply(x: mx.array) -> mx.array:
        b, h, ww, _ = x.shape
        y = (x @ w).reshape(b, h, ww, 2, 2, o).transpose(0, 1, 3, 2, 4, 5).reshape(b, 2 * h, 2 * ww, o)
        return y + bias

    return apply


def _upsample(seq: Any) -> Callable[[mx.array], mx.array]:
    """`MaskDecoderHQ`'s `ConvTranspose2d, LayerNorm2d, GELU, ConvTranspose2d` in float32."""
    up1, norm, up2 = _conv_t2(seq[0]), layer_norm(seq[1]), _conv_t2(seq[3])
    return lambda x: up2(gelu(norm(up1(x))))


class MlxSamEncoder:
    """`[B, S, S, 3]` normalised, padded images (float32) -> float32 embedding `[B, S/16, S/16, 256]` (channels last).

    With `hq` (a `MaskDecoderHQ`) the call returns `(embedding, hq_features [B, S/4, S/4, 32])`. `neck_dtype` is the
    dtype of the neck's two convolutions (`dtype` if not given).
    """

    def __init__(self, enc: Any, dtype: mx.Dtype, hq: Any = None, neck_dtype: mx.Dtype | None = None) -> None:
        """The MLX layers of the upstream `ImageEncoderViT` `enc`, in `dtype` (the neck's output float32)."""
        d, nd = dtype, neck_dtype or dtype
        conv = enc.patch_embed.proj
        p, c = conv.kernel_size[0], conv.out_channels
        patch_w = arr(conv.weight.permute(2, 3, 1, 0).reshape(-1, c), d)  # [(row, col, channel), C]
        patch_b = arr(conv.bias, d)
        pos = arr(enc.pos_embed[0], d)
        tokens = int(enc.pos_embed.shape[1])
        blocks = [_block(blk, tokens, d) for blk in enc.blocks]
        first_global = next((i for i, blk in enumerate(enc.blocks) if blk.window_size == 0), None)
        if hq is not None and first_global is None:
            msg = "HQ-SAM needs a global-attention block (its early feature)"
            raise ValueError(msg)
        n = enc.neck  # conv 1x1, LayerNorm2d, conv 3x3, LayerNorm2d
        neck1 = arr(n[0].weight.flatten(1).T, nd)
        neck_norm1, neck_norm2 = layer_norm(n[1], nd), layer_norm(n[3], nd)
        neck3 = arr(n[2].weight.permute(0, 2, 3, 1), nd)  # OHWI
        hq_embed = _upsample(hq.embedding_encoder) if hq is not None else None
        hq_vit = _upsample(hq.compress_vit_feat) if hq is not None else None

        @mx.compile
        def stem(x: mx.array) -> mx.array:
            b, s = x.shape[0], x.shape[1]
            t = s // p
            x = x.astype(d).reshape(b, t, p, t, p, 3).transpose(0, 1, 3, 2, 4, 5).reshape(b, t, t, -1)
            return mx.addmm(patch_b, x, patch_w) + pos

        @mx.compile
        def neck(x: mx.array) -> mx.array:
            return neck_norm2(mx.conv2d(neck_norm1(x.astype(nd) @ neck1), neck3, padding=1)).astype(mx.float32)

        def heads(y: mx.array, early: mx.array) -> mx.array:
            return hq_embed(y) + hq_vit(early.astype(mx.float32)) if hq_embed and hq_vit else y

        self.stem, self.blocks, self.neck, self.heads = stem, blocks, neck, mx.compile(heads)
        self.first_global, self.hq = first_global, hq is not None

    def __call__(self, x: mx.array) -> mx.array | tuple[mx.array, mx.array]:
        """The embedding (and SAM-HQ's feature) of a batch of encoder inputs, channels last."""
        x = self.stem(x)
        early = None
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            mx.eval(x)
            if i == self.first_global:
                early = x
        y = self.neck(x)
        if not self.hq or early is None:
            return y
        mx.eval(y)
        return y, self.heads(y, early)
