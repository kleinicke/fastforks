"""Inference fast paths for the transformers Mask2Former / OneFormer networks, patched into their modules in place.

`MaskFormer(model, dtype, kernels=..., task_inputs=...)` takes a `Mask2FormerForUniversalSegmentation` or
`OneFormerForUniversalSegmentation` (Swin backbone, multi-scale deformable attention pixel decoder, masked-attention
transformer decoder) and runs it on one normalised image padded to a multiple of 32. The transformers modules and
weights stay; only how some of them compute changes (the same math in another association or precision):

- Swin layers (one image, any size): LayerNorm + pad + cyclic shift + window partition is one gather through an index
  table (padding reads a zero row: transformers pads after the LayerNorm), window reverse + shift back + crop +
  residual is the inverse gather. Windows are ordered interior first: only the border windows (last window row and
  column) can mix shift regions, so the interior runs SDPA with the relative-position bias alone and only the border
  windows add the shift mask (-100, as transformers). q / k / v are one GEMM. Index tables are tiny and cached for the
  last few feature-map sizes. The backbone's stage outputs are channels-last views of the normed tokens (no copies).
- OneFormer: the task token of the fixed task is computed once in float32 (transformers casts the token ids to the
  model dtype first, which rounds them in fp16); the query transformer (on the 1/32 features) stays float32 inside an
  fp16 model, its `nn.MultiheadAttention`s through SDPA; the decoder layers' "unmask fully masked rows" is a
  `masked_fill_` (transformers indexes with `torch.where`, a host sync).
- `kernels` (fp16 on CUDA, `fvm_seg`): the Swin LayerNorm + gather and the inverse gather + residual + LayerNorm each
  in one kernel, and the pixel decoder's multi-scale deformable self-attention after its projections in one kernel
  that takes each query's reference point from its position (transformers' pixel decoders never pad: valid ratios 1),
  softmax and sampling in float32. OneFormer's query-transformer cross-attention over the
  1/4-scale memory runs its key / value projections and SDPA in fp16 (softmax and sums in float32); its decoder layers'
  masked cross-attention runs through SDPA with one keep mask for all heads (no `[heads, queries, keys]` scores, no
  attention weights); Mask2Former's masked cross-attention likewise (one block mask for all heads). The decoders'
  attention masks come from the mask features resized to each attention size once per call (bilinear resizing is
  linear: `resize(E F) = E resize(F)`), so only the last prediction head forms full-size masks (`_head_masks`).
  `group_silu`: the pixel decoder's GroupNorms (+ the ReLU after them) keep the channels-last maps of its convolutions
  (native GroupNorm copies them to NCHW and the next convolution back).
"""

from __future__ import annotations

import functools
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
import torch.nn.functional as F

from fastforks._core.errors import BackendUnavailableError
from fastforks._core.kernels import note_fallback
from fastforks._core.mlx_cast import to_run_dtype
from fastforks._core.model import eager_in_compile
from fastforks._core.patch import base_type, override
from fastforks._core.upload import capture_uploads_active, retain_for_cuda_graph
from fastforks._optimize.conv_ops import linear
from fastforks.kernels import fvm_seg
from fastforks.shared.activations import linear_relu as _linear_relu
from fastforks.shared.cuda_graphs import SmallShapeGraphs
from fastforks.shared.sine_position import detr_position

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["MaskFormer"]

GRAPH_PIXELS = 640**2  # largest input with a CUDA graph where the cache does not time it (Windows)
_Hf = Any  # transformers modules: attribute access the type checker cannot follow


class _Geom(NamedTuple):
    """Window layout of one Swin layer type on one feature-map size."""

    windows: int
    rows: int  # windows x window area
    interior: int  # windows that need no shift mask (they come first)
    idx: torch.Tensor  # [rows] source token per window row, `tokens` (the zero row) for padding
    idx_k: torch.Tensor  # the same as int32, -1 for padding (kernel)
    inv: torch.Tensor  # [tokens] window row per token
    inv_k: torch.Tensor
    mask: torch.Tensor | None  # [border windows, T, T] shift mask (0 / -100), float32

    def retain(self, *, fused: bool) -> None:
        """Keep the geometry read by a recording alive until graph release."""
        # These tables are shared across models and can be evicted during later requests.
        retain_for_cuda_graph(*((self.idx_k, self.inv_k) if fused else (self.idx, self.inv)))
        if self.mask is not None:
            retain_for_cuda_graph(self.mask)


def _interior_first(nh: int, nw: int) -> torch.Tensor:
    """Window indices of an `nh x nw` grid: interior windows first, then the last column, then the last row.

    Each part is row-major: a stable sort by "is border", without a sort op (the ONNX exporter has no stable sort).
    """
    k = torch.arange((nh - 1) * (nw - 1))
    interior = k // max(nw - 1, 1) * nw + k % max(nw - 1, 1)
    last_col = torch.arange(nh - 1) * nw + nw - 1
    last_row = (nh - 1) * nw + torch.arange(nw)
    return torch.cat([interior, last_col, last_row])


@functools.lru_cache(maxsize=16)
def _geom(h: int, w: int, ws: int, s: int, device: torch.device, grid: bool = False) -> _Geom:  # noqa: FBT001, FBT002, PLR0913, PLR0917
    """`grid`: windows in row-major grid order, no mask (`swin_attn` masks the shift regions itself)."""
    hp, wp = -(-h // ws) * ws, -(-w // ws) * ws
    nh, nw = hp // ws, wp // ws
    gy, gx = torch.meshgrid(torch.arange(nh), torch.arange(nw), indexing="ij")
    wy, wx = gy.flatten(), gx.flatten()  # no comprehension / nonzero: dynamo compiles this fullgraph
    if s > 0 and not grid:
        order = _interior_first(nh, nw)
        interior = (nh - 1) * (nw - 1)
    else:
        order, interior = torch.arange(nh * nw), nh * nw
    wy, wx = wy[order], wx[order]
    iy, ix = torch.arange(ws).repeat_interleave(ws), torch.arange(ws).repeat(ws)
    y, x = wy[:, None] * ws + iy[None], wx[:, None] * ws + ix[None]  # shifted padded-grid coordinates [windows, T]
    sy, sx = (y + s) % hp, (x + s) % wp  # torch.roll(-s): out[i] = in[i + s]
    valid = ((sy < h) & (sx < w)).flatten()
    src = (sy * w + sx).flatten()
    n, rows = h * w, nh * nw * ws * ws
    # max(n + 1, rows): TensorRT's ScatterElements wants indices no longer than the data (padded windows: rows > n)
    inv = torch.zeros(max(n + 1, rows), dtype=torch.long)
    inv = inv.scatter_(0, torch.where(valid, src, n), torch.arange(rows))[:n]
    mask = None
    if s > 0 and interior < nh * nw and not grid:  # transformers `get_attn_mask` regions, border windows only
        reg = ((y >= hp - ws).long() + (y >= hp - s).long()) * 3 + (x >= wp - ws).long() + (x >= wp - s).long()
        rb = reg[interior:]
        mask = torch.where(rb[:, None, :] != rb[:, :, None], -100.0, 0.0).to(device)
    return _Geom(
        windows=nh * nw,
        rows=rows,
        interior=interior,
        idx=torch.where(valid, src, n).to(device),
        idx_k=torch.where(valid, src, -1).to(device, torch.int32),
        inv=inv.to(device),
        inv_k=inv.to(device, torch.int32),
        mask=mask,
    )


def _grid(n: int, per_block: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    return (min(-(-n // per_block), 65535 * 8), 1, 1), (256, 1, 1)


def _swin_layer(  # the signature of transformers' `SwinLayer.forward`
    self: _Hf,
    hidden_states: torch.Tensor,
    input_dimensions: tuple[int, int],
    always_partition: bool = False,  # noqa: FBT001, FBT002
    **kw: _Hf,
) -> tuple[torch.Tensor, None]:
    """`SwinLayer.forward` (one image): gathers instead of pad / roll / partition, SDPA on the windows."""
    h, w = input_dimensions
    ws, s = self.ff_window, self.ff_shift
    b, n, c = hidden_states.shape
    if b != 1 or (min(h, w) <= ws and not always_partition):
        out = base_type(self).forward(self, hidden_states, input_dimensions, always_partition, **kw)
        self.window_size, self.shift_size = ws, s  # transformers clamps them on small maps
        return out
    a = self.attention
    hd = a.head_dim
    nh = c // hd
    t = ws * ws
    ln1, ln2 = self.layernorm_before, self.layernorm_after
    x = hidden_states.reshape(n, c)
    fused = self.ff_kernels and x.is_cuda and x.dtype == torch.float16
    fa = self.ff_attn  # `swin_attn` (q / k / v rows in 16-byte steps: C % 8 == 0)
    fa = fa if fused and fa is not None and (ws, hd) == (fa.WINDOW, fa.HEAD_DIM) and c % 8 == 0 else None
    geom = _geom.__wrapped__ if torch.compiler.is_compiling() else _geom  # dynamo warns on lru_cache
    g = geom(h, w, ws, s, hidden_states.device, fa is not None)
    if not torch.compiler.is_compiling() and capture_uploads_active():
        g.retain(fused=fused)
    if fused:
        win = x.new_empty((g.rows, c))
        args = (x, g.idx_k, ln1.weight, ln1.bias, win, g.rows, c, float(ln1.eps))
        fvm_seg.load(x.device).launch("ln_gather_h", *_grid(g.rows, 8), *args)
    else:
        xl = F.layer_norm(x, (c,), ln1.weight, ln1.bias, ln1.eps)
        win = torch.cat([xl, to_run_dtype(xl.new_zeros(1, c), xl.dtype)]).index_select(0, g.idx)  # MLX twin: f32
    qkv = (
        (linear if fused else F.linear)(win, a.ff_qkv_w, a.ff_qkv_b)
        .view(g.windows, t, 3, nh, hd)
        .permute(2, 0, 3, 1, 4)
    )
    q, k, v = qkv.unbind(0)
    rpb, ni = a.ff_rpb, g.interior
    if fa is not None:  # [1, windows, T, heads, head dim]: the projection's row layout
        o = fa.attention(q[None], k[None], v[None], rpb[0], -(-w // ws), s).view(g.rows, c)
    elif g.mask is None:
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=rpb.expand(g.windows, -1, -1, -1), scale=a.scaling)
    else:
        bm = rpb + to_run_dtype(g.mask[:, None], x.dtype)  # .to: a no-op in the float32 MLX twin
        o = F.scaled_dot_product_attention(q[ni:], k[ni:], v[ni:], attn_mask=bm, scale=a.scaling)
        if ni:
            oi = F.scaled_dot_product_attention(
                q[:ni], k[:ni], v[:ni], attn_mask=rpb.expand(ni, -1, -1, -1), scale=a.scaling
            )
            o = torch.cat([oi, o])
    if fa is None:
        o = o.transpose(1, 2).reshape(g.rows, c)
    o = a.o_proj(o)
    if fused:
        hs, y = x.new_empty((n, c)), x.new_empty((n, c))
        args = (o, g.inv_k, x, ln2.weight, ln2.bias, hs, y, n, c, float(ln2.eps))
        fvm_seg.load(x.device).launch("gather_add_ln_h", *_grid(n, 8), *args)
    else:
        hs = x + o.index_select(0, g.inv)
        y = F.layer_norm(hs, (c,), ln2.weight, ln2.bias, ln2.eps)
    return _swin_mlp(self, y, hs, fused=fused).view(b, n, c), None


def _swin_backbone(self: _Hf, pixel_values: torch.Tensor, **_kw: _Hf) -> _Hf:
    """`SwinBackbone.forward` (always partition, the stages' states before downsampling) without layout copies.

    Each output stage's LayerNorm tokens `[B, H W, C]` become a channels-last `[B, C, H, W]` view; transformers copies
    them to NCHW, back to NHWC for the LayerNorm and to NCHW again (and the unused stem), and the channels-last
    convolutions of the pixel decoder copy them back.
    """
    hs, dims = self.swin.embeddings(pixel_values)
    maps = []
    for name, stage in zip(self.stage_names[1:], self.swin.encoder.layers, strict=True):
        for block in stage.blocks:
            hs = block(hs, dims, always_partition=True)[0]
        if name in self.out_features:
            b, _, c = hs.shape
            maps.append(self.hidden_states_norms[name](hs).view(b, *dims, c).permute(0, 3, 1, 2))
        if stage.downsample is not None:
            hs = stage.downsample(hs, dims)
            dims = ((dims[0] + 1) // 2, (dims[1] + 1) // 2)
    return sys.modules[base_type(self).__module__].BackboneOutput(feature_maps=tuple(maps))


def _swin_mlp(self: _Hf, y: torch.Tensor, hs: torch.Tensor, *, fused: bool) -> torch.Tensor:
    """`hs + mlp(y)`; `vit_gemm`: GELU and residual in the GEMM epilogues, written into hs (this layer's own sum)."""
    mlp, gemm = self.mlp, self.ff_gemm if fused else None
    if gemm is None:
        return mlp(y) + hs
    hid = gemm.gemm(y, mlp.fc1.weight, mlp.fc1.bias, gelu=True)
    return gemm.gemm(hid, mlp.fc2.weight, mlp.fc2.bias, res=hs, out=hs)


@functools.lru_cache(maxsize=16)
def _msda_meta(shapes: tuple[tuple[int, int], ...], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    starts = [sum(h * w for h, w in shapes[:i]) for i in range(len(shapes))]
    flat = [v for hw in shapes for v in hw]
    return torch.tensor(flat, dtype=torch.int32, device=device), torch.tensor(starts, dtype=torch.int32, device=device)


def _pixel_decoder(self: _Hf, features: Sequence[torch.Tensor], **_kw: _Hf) -> SimpleNamespace:
    """Both models' pixel decoder on the kernels, without the masks and reference points of padded images.

    Transformers uploads the level shapes for them, which waits for the GPU (and no CUDA graph can hold).
    """
    levels = [
        project(x) for project, x in zip(self.input_projections, features[::-1][: self.num_feature_levels], strict=True)
    ]
    shapes = [(int(x.shape[2]), int(x.shape[3])) for x in levels]
    hidden = torch.cat([x.flatten(2).transpose(1, 2) for x in levels], 1)
    position = torch.cat(
        [
            self.position_embedding(x.shape, x.device, x.dtype).flatten(2).transpose(1, 2) + embed
            for x, embed in zip(levels, self.level_embed, strict=True)
        ],
        1,
    )
    for layer in self.encoder.layers:
        hidden = layer(hidden, None, position_embeddings=position, spatial_shapes_list=shapes)[0]
    parts = hidden.split([h * w for h, w in shapes], 1)
    maps = [x.transpose(1, 2).unflatten(2, shape) for x, shape in zip(parts, shapes, strict=True)]
    one = hasattr(self, "lateral_convs")  # OneFormer's names
    lateral = self.lateral_convs if one else self.lateral_convolutions
    output = self.output_convs if one else self.output_convolutions
    y = maps[-1]
    for i, x in enumerate(features[: self.num_fpn_levels][::-1]):
        fine = lateral[i](x)
        y = output[i](fine + F.interpolate(y, fine.shape[-2:], mode="bilinear", align_corners=False))
        maps.append(y)
    return SimpleNamespace(
        mask_features=self.mask_projection(y), multi_scale_features=tuple(maps[: self.num_feature_levels])
    )


def _msda_torch(
    self: _Hf,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor | None,
    position_embeddings: torch.Tensor | None,
    spatial_shapes_list: Sequence[tuple[int, int]] | None,
    **kw: _Hf,
) -> tuple[torch.Tensor, torch.Tensor]:
    """OneFormer's `MultiscaleDeformableAttention.forward` without its tensor shape check (2-d reference points)."""
    if encoder_hidden_states is None:
        encoder_hidden_states = hidden_states
    q = hidden_states if position_embeddings is None else hidden_states + position_embeddings
    b, s, c = encoder_hidden_states.shape
    nh, levels, points = self.n_heads, self.n_levels, self.n_points
    value = self.value_proj(encoder_hidden_states)
    if kw.get("attention_mask") is not None:
        value = value.masked_fill(kw["attention_mask"][..., None], 0.0)
    value = value.view(b, s, nh, c // nh)
    nq = q.shape[1]
    off = self.sampling_offsets(q).view(b, nq, nh, levels, points, 2)
    w = torch.softmax(self.attention_weights(q).view(b, nq, nh, levels * points), -1).view(b, nq, nh, levels, points)
    ref, shapes = kw["reference_points"], kw["spatial_shapes"]
    norm = torch.stack([shapes[..., 1], shapes[..., 0]], -1)
    loc = ref[:, :, None, :, None, :] + off / norm[None, None, None, :, None, :]
    out = self.ff_msda_torch(value, list(spatial_shapes_list or ()), loc, w)
    return self.output_proj(out), w


def _msda(
    self: _Hf,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor | None = None,
    position_embeddings: torch.Tensor | None = None,
    spatial_shapes_list: Sequence[tuple[int, int]] | None = None,
    **kw: _Hf,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The pixel decoder's `MultiscaleDeformableAttention.forward` (self-attention, no padding) as one kernel."""
    if (
        not self.ff_kernels
        or hidden_states.dtype != torch.float16
        or not hidden_states.is_cuda
        or encoder_hidden_states is None
        or spatial_shapes_list is None
        or encoder_hidden_states.shape != hidden_states.shape
    ):
        if self.ff_kernels:
            note_fallback("fvm_seg", "deformable attention other than unpadded self-attention")
        if type(self).__name__.startswith("OneFormer"):  # its shape check on a tensor breaks the dynamo graph
            return _msda_torch(
                self, hidden_states, encoder_hidden_states, position_embeddings, spatial_shapes_list, **kw
            )
        return base_type(self).forward(
            self,
            hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            position_embeddings=position_embeddings,
            spatial_shapes_list=spatial_shapes_list,
            **kw,
        )
    q = hidden_states if position_embeddings is None else hidden_states + position_embeddings
    b, s, c = encoder_hidden_states.shape
    nh, levels, points = self.n_heads, self.n_levels, self.n_points
    value = self.value_proj(encoder_hidden_states)
    off = self.sampling_offsets(q)
    logit = self.attention_weights(q)
    shapes, starts = _msda_meta(tuple((int(h), int(w)) for h, w in spatial_shapes_list), value.device)
    retain_for_cuda_graph(shapes, starts)
    out = torch.empty_like(value)
    n = b * s * nh * (c // nh // 2)
    args = (value, off, logit, shapes, starts, out, b, s, nh, c // nh, levels, points)
    fvm_seg.load(value.device).launch("msda_self_h", *_grid(n, 256), *args)
    return self.output_proj(out), None


def _oneformer_layer(  # noqa: PLR0913, PLR0917 - the signature of transformers' layer
    self: _Hf,
    index: int,
    output: torch.Tensor,
    multi_stage_features: list[torch.Tensor],
    multi_stage_positional_embeddings: list[torch.Tensor],
    attention_mask: torch.Tensor,
    query_embeddings: torch.Tensor | None = None,
    output_attentions: bool | None = False,  # noqa: FBT001, FBT002
) -> tuple[torch.Tensor, ...]:
    """The transformers `OneFormerTransformerDecoderLayer.forward`, the full-row unmasking as `masked_fill_`."""
    level = index % self.num_feature_levels
    attention_mask.masked_fill_((attention_mask.sum(-1) == attention_mask.shape[-1])[..., None], value=False)
    output, cross = self.cross_attn(
        output,
        multi_stage_features[level],
        memory_mask=attention_mask,
        memory_key_padding_mask=None,
        pos=multi_stage_positional_embeddings[level],
        query_pos=query_embeddings,
    )
    output, self_w = self.self_attn(output, output_mask=None, output_key_padding_mask=None, query_pos=query_embeddings)
    output = self.ffn(output)
    return (output, self_w, cross) if output_attentions else (output,)


def _oneformer_layer_keep(  # noqa: PLR0913, PLR0917 - the signature of transformers' layer
    self: _Hf,
    index: int,
    output: torch.Tensor,
    multi_stage_features: list[torch.Tensor],
    multi_stage_positional_embeddings: list[torch.Tensor],
    attention_mask: torch.Tensor,
    query_embeddings: torch.Tensor | None = None,
    output_attentions: bool | None = False,  # noqa: FBT001, FBT002
) -> tuple[torch.Tensor] | tuple[torch.Tensor, None, None]:
    """`_oneformer_layer` with the keep mask of `_prediction_heads_keep`: the masked cross-attention through SDPA.

    No attention weights: with `output_attentions` (the checkpoints' config) the layer returns `None` for them.
    """
    if self.cross_attn.normalize_before:
        msg = "OneFormer kernels: pre-norm decoder layers are not supported; use mode='portable'"
        raise BackendUnavailableError(msg)
    level = index % self.num_feature_levels
    keep = attention_mask.logical_or_(attention_mask.any(-1, keepdim=True).logical_not_())  # [B, 1, Q, N]
    c = self.cross_attn
    a = c.multihead_attn
    mem, pos = multi_stage_features[level], multi_stage_positional_embeddings[level]
    q_in = output if query_embeddings is None else output + query_embeddings
    lq, b, e = output.shape
    nh = a.num_heads
    d = e // nh
    w, bias = a.in_proj_weight, a.in_proj_bias
    q = linear(q_in, w[:e], bias[:e]).view(lq, b, nh, d).permute(1, 2, 0, 3)
    k = linear(mem + pos, w[e : 2 * e], bias[e : 2 * e]).view(mem.shape[0], b, nh, d).permute(1, 2, 0, 3)
    v = linear(mem, w[2 * e :], bias[2 * e :]).view(mem.shape[0], b, nh, d).permute(1, 2, 0, 3)
    o = F.scaled_dot_product_attention(q, k, v, attn_mask=keep)
    o = linear(o.permute(2, 0, 1, 3).reshape(lq, b, e), a.out_proj.weight, a.out_proj.bias)
    output = c.norm(output + o)
    output, _ = self.self_attn(output, output_mask=None, output_key_padding_mask=None, query_pos=query_embeddings)
    output = self.ffn(output)
    return (output, None, None) if output_attentions else (output,)


def _head_masks(
    self: _Hf, emb: torch.Tensor, features: torch.Tensor, size: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """A decoder prediction head's mask logits and its attention-mask logits at `size` (None for the last head).

    Only the last head's full-size masks are an output; the earlier heads' masks feed only the next layer's attention
    mask, so they are `E resize(F)` at `size` (the features resized once per call) instead of `resize(E F)`: no
    full-size masks or their resize. A new features tensor starts a call; the last head (`ff_last`) ends it.
    """
    if features is not self.ff_feat:
        self.ff_feat, self.ff_down, self.ff_calls = features, {}, 0
    i = self.ff_calls
    self.ff_calls = i + 1
    if i >= self.ff_last:
        self.ff_feat, self.ff_down = None, {}
        return torch.einsum("bqc,bchw->bqhw", emb, features), None
    down = self.ff_down.get(size)
    if down is None:
        down = self.ff_down[size] = F.interpolate(features, size=size, mode="bilinear", align_corners=False)
    m = torch.einsum("bqc,bchw->bqhw", emb, down)
    return m, m


def _identity(x: torch.Tensor) -> torch.Tensor:
    return x


def _group_norm_cl(self: _Hf, x: torch.Tensor) -> torch.Tensor:
    """GroupNorm (+ the ReLU that followed it) on a channels-last fp16 map, written channels-last.

    `group_silu` statistics (float32 mean, rstd per sample and group), then native GroupNorm's float32 per-channel
    affine `x * (rstd w) + (b - mean rstd w)` in one pass.
    """
    n, c = x.shape[:2]
    g = self.num_groups
    if not (x.is_cuda and x.dtype == torch.float16 and x.is_contiguous(memory_format=torch.channels_last)):
        note_fallback("group_silu", "GroupNorm of a map that is not fp16 channels-last on CUDA")
        y = F.group_norm(x, g, self.weight, self.bias, self.eps)
        return y.relu_() if self.ff_relu else y
    stats = self.ff_stats(x, g, self.eps).view(n, g, 2)
    scale = stats[..., 1:] * self.ff_weight.view(g, -1)
    shift = self.ff_bias - (stats[..., :1] * scale).view(n, c, 1, 1)
    y = torch.addcmul(shift, x, scale.view(n, c, 1, 1), out=torch.empty_like(x))
    return y.relu_() if self.ff_relu else y


def _head_state(m: _Hf, last: int) -> None:
    m.ff_last, m.ff_calls, m.ff_feat, m.ff_down = last, 0, None, {}


def _prediction_heads_keep(
    self: _Hf, output: torch.Tensor, mask_features: torch.Tensor, attention_mask_target_size: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Transformers' `forward_prediction_heads` with a keep mask for all heads.

    The attention mask is `[B, 1, Q, N]` (True: attend) instead of the `[B * heads, Q, N]` block mask.
    """
    decoder_output = self.decoder_norm(output).transpose(0, 1)
    outputs_class = self.class_embed(decoder_output)
    outputs_mask, m = _head_masks(self, self.mask_embed(decoder_output), mask_features, attention_mask_target_size)
    keep = None if m is None else (m.sigmoid() < 0.5).logical_not_().flatten(2).unsqueeze(1)  # noqa: PLR2004
    return outputs_class, outputs_mask, keep


def _mha_sdpa(
    self: _Hf, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *args: _Hf, **kw: _Hf
) -> tuple[torch.Tensor, None]:
    """`nn.MultiheadAttention` (sequence first, no masks) through SDPA: no `[heads, queries, keys]` score matrix."""
    if args or kw.get("key_padding_mask") is not None or kw.get("attn_mask") is not None or self.batch_first:
        return base_type(self).forward(self, query, key, value, *args, **kw)
    lq, b, e = query.shape
    nh = self.num_heads
    d = e // nh
    w, bias = self.in_proj_weight, self.in_proj_bias
    q = F.linear(query, w[:e], bias[:e]).view(lq, b, nh, d).permute(1, 2, 0, 3)
    k = F.linear(key, w[e : 2 * e], bias[e : 2 * e]).view(key.shape[0], b, nh, d).permute(1, 2, 0, 3)
    v = F.linear(value, w[2 * e :], bias[2 * e :]).view(value.shape[0], b, nh, d).permute(1, 2, 0, 3)
    o = F.scaled_dot_product_attention(q, k, v)
    return F.linear(o.permute(2, 0, 1, 3).reshape(lq, b, e), self.out_proj.weight, self.out_proj.bias), None


def _mha_block_mask(
    self: _Hf, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *args: _Hf, **kw: _Hf
) -> tuple[torch.Tensor, None]:
    """`nn.MultiheadAttention` (sequence first) with a block mask `[B, 1, Lq, Lk]` through SDPA.

    The mask is True where blocked, one for all heads; no score matrix, no attention weights (`None`).
    """
    mask = kw.get("attn_mask")
    if args or kw.get("key_padding_mask") is not None or mask is None or mask.dim() != 4 or self.batch_first:  # noqa: PLR2004
        return base_type(self).forward(self, query, key, value, *args, **kw)
    lq, b, e = query.shape
    nh = self.num_heads
    d = e // nh
    w, bias = self.in_proj_weight, self.in_proj_bias
    q = linear(query, w[:e], bias[:e]).view(lq, b, nh, d).permute(1, 2, 0, 3)
    k = linear(key, w[e : 2 * e], bias[e : 2 * e]).view(key.shape[0], b, nh, d).permute(1, 2, 0, 3)
    v = linear(value, w[2 * e :], bias[2 * e :]).view(value.shape[0], b, nh, d).permute(1, 2, 0, 3)
    o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.logical_not())
    return linear(o.permute(2, 0, 1, 3).reshape(lq, b, e), self.out_proj.weight, self.out_proj.bias), None


def _mask2former_predictor(
    self: _Hf, outputs: torch.Tensor, pixel_embeddings: torch.Tensor, attention_mask_target_size: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Transformers' `Mask2FormerMaskPredictor.forward` with one block mask `[B, 1, Q, N]` for all heads.

    The same mask values as the `[B * heads, Q, N]` mask, for `_mha_block_mask`.
    """
    mask_embeddings = self.mask_embedder(outputs.transpose(0, 1))
    outputs_mask, m = _head_masks(self, mask_embeddings, pixel_embeddings, attention_mask_target_size)
    return outputs_mask, None if m is None else (m.sigmoid() < 0.5).flatten(2).unsqueeze(1)  # noqa: PLR2004


def _mha_cross_half(
    self: _Hf, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, *args: _Hf, **kw: _Hf
) -> tuple[torch.Tensor, None]:
    """The query transformer's cross-attention over the 1/4-scale memory (kernels, CUDA).

    Key / value projections and SDPA in fp16 (the fused kernel's softmax and sums in float32), query and output
    projections in float32.
    """
    if not key.is_cuda or args or any(kw.get(n) is not None for n in ("key_padding_mask", "attn_mask")):
        return _mha_sdpa(self, query, key, value, *args, **kw)
    lq, b, e = query.shape
    nh = self.num_heads
    d = e // nh
    w, bias = self.in_proj_weight, self.in_proj_bias
    q = linear(query, w[:e], bias[:e]).view(lq, b, nh, d).permute(1, 2, 0, 3).half()
    k = linear(key.half(), self.ff_kv_w[:e], self.ff_kv_b[:e]).view(key.shape[0], b, nh, d).permute(1, 2, 0, 3)
    v = linear(value.half(), self.ff_kv_w[e:], self.ff_kv_b[e:]).view(key.shape[0], b, nh, d).permute(1, 2, 0, 3)
    o = F.scaled_dot_product_attention(q, k, v).float()
    return linear(o.permute(2, 0, 1, 3).reshape(lq, b, e), self.out_proj.weight, self.out_proj.bias), None


def _cast(o: _Hf, src: torch.dtype, dst: torch.dtype) -> _Hf:
    if isinstance(o, torch.Tensor):
        return o.to(dst) if o.dtype == src else o
    if isinstance(o, (list, tuple)):
        return type(o)(_cast(v, src, dst) for v in o)
    if isinstance(o, dict):
        return {k: _cast(v, src, dst) for k, v in o.items()}
    return o


def _float32_island(mod: torch.nn.Module, dtype: torch.dtype, keep: tuple[int, ...] = ()) -> None:
    """Run `mod` in float32 inside a `dtype` model (inputs cast up except positional `keep`, outputs cast back)."""
    mod.float()
    mod.register_forward_pre_hook(
        lambda _m, a, k: (
            tuple(v if i in keep else _cast(v, dtype, torch.float32) for i, v in enumerate(a)),
            _cast(k, dtype, torch.float32),
        ),
        with_kwargs=True,
    )
    mod.register_forward_hook(lambda _m, _a, o: _cast(o, torch.float32, dtype))


class _TaskToken(torch.nn.Module):
    """OneFormer's task MLP output for the fixed task (computed once in float32)."""

    token: torch.Tensor

    def __init__(self, token: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("token", token, persistent=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.token.expand(inputs.shape[0], -1)


def _group_norms_cl(model: _Hf, device: torch.device) -> None:
    """Patch every affine GroupNorm inside a `Sequential` to `_group_norm_cl`, a ReLU right after it into the norm."""
    from fastforks.kernels import group_silu  # noqa: PLC0415 - loaded only for the cards that list it

    group_silu.load(device)
    for m in model.modules():
        if isinstance(m, torch.nn.Sequential):
            for i, gn in enumerate(m):
                if isinstance(gn, torch.nn.GroupNorm) and gn.affine:
                    relu = i + 1 < len(m) and isinstance(m[i + 1], torch.nn.ReLU)
                    _patch(gn, _group_norm_cl, ff_stats=group_silu.group_stats, ff_relu=relu)
                    gn.register_buffer("ff_weight", gn.weight.detach().float(), persistent=False)
                    gn.register_buffer("ff_bias", gn.bias.detach().float().view(1, -1, 1, 1), persistent=False)
                    if relu:
                        m[i + 1] = torch.nn.Identity()


def _patch(m: _Hf, fn: _Hf, **attrs: _Hf) -> None:
    for k, v in attrs.items():
        setattr(m, k, v)
    override(m, fn)


def _even(m: _Hf, what: str, n: int) -> None:
    """The fvm_seg kernels read fp16 pairs (half2): checked on the host instead of misreading odd sizes."""
    if n % 2:
        msg = f"fvm_seg needs an even {what}, {type(m).__name__} has {n}; use mode='portable'"
        raise BackendUnavailableError(msg)


def _upstream_sine_position_embedding(
    self: _Hf, shape: torch.Size, device: torch.device | str, dtype: torch.dtype, mask: torch.Tensor | None = None
) -> torch.Tensor:
    return base_type(self).forward(self, shape, device, dtype, mask)


_eager_sine_position_embedding = eager_in_compile(_upstream_sine_position_embedding)


def _sine_position_embedding(
    self: _Hf, shape: torch.Size, device: torch.device | str, dtype: torch.dtype, mask: torch.Tensor | None = None
) -> torch.Tensor:
    """Keep the upstream half-precision floor division out of Inductor's Triton lowering."""
    if dtype == torch.float16 and not torch.compiler.is_exporting():
        return _eager_sine_position_embedding(self, shape, device, dtype, mask)
    # to_run_dtype: the float32 table would lift a float16 MLX replay (of the float32 twin) to float32
    return to_run_dtype(_upstream_sine_position_embedding(self, shape, device, dtype, mask), dtype)


def _positions(
    self: _Hf, shape: torch.Size, device: torch.device, dtype: torch.dtype, _mask: torch.Tensor | None = None
) -> torch.Tensor:
    """The position embedding from float32 angles; Transformers keeps its last one, with the memory of a CUDA graph."""
    n, _, h, w = shape
    d = 2 * self.num_position_features
    table = detr_position(h, w, d, device, float(self.temperature)).to(dtype)
    return table.transpose(1, 2).reshape(1, d, h, w).expand(n, -1, -1, -1)


def patch_swin(model: _Hf, *, kernels: bool) -> None:
    """The Swin layers and `SwinBackbone` of a transformers model through the gathers above (`fvm_seg` with `kernels`).

    `kernels` needs fp16 CUDA inputs at run time (else the torch gathers) and an even channel count (checked here).
    """
    for m in model.modules():
        if type(m).__name__ == "SwinLayer":
            _patch_swin_layer(m, kernels=kernels)
        elif type(m).__name__ == "SwinBackbone":
            override(m, _swin_backbone)


def _patch_swin_layer(m: _Hf, *, kernels: bool) -> None:
    if kernels:
        _even(m, "channel count", int(m.layernorm_before.normalized_shape[0]))
    a = m.attention
    qkv_b = [a.q_proj.bias, a.k_proj.bias, a.v_proj.bias]
    bufs = {
        "ff_qkv_w": torch.cat([a.q_proj.weight, a.k_proj.weight, a.v_proj.weight]),
        "ff_qkv_b": torch.cat(qkv_b) if all(v is not None for v in qkv_b) else None,
        "ff_rpb": a.relative_position_bias(),  # [1, heads, T, T], weights only
    }
    for k, v in bufs.items():
        a.register_buffer(k, None if v is None else v.detach(), persistent=False)
    _patch(
        m, _swin_layer, ff_window=int(m.window_size), ff_shift=int(m.shift_size), ff_kernels=kernels,
        ff_gemm=None, ff_attn=None,
    )  # fmt: skip


def _patch_backbone_and_decoder(model: _Hf, *, kernels: bool) -> None:
    for m in model.modules():
        if type(m).__name__ == "SwinLayer":
            _patch_swin_layer(m, kernels=kernels)
        elif type(m).__name__.endswith("PixelDecoderEncoderMultiscaleDeformableAttention"):
            if kernels:
                _even(m, "head dim", int(m.d_model) // int(m.n_heads))
            torch_fn = getattr(sys.modules[base_type(m).__module__], "multi_scale_deformable_attention", None)
            _patch(m, _msda, ff_kernels=kernels, ff_msda_torch=torch_fn)  # the library's own pure-torch kernel
        elif type(m).__name__ == "SwinBackbone":
            override(m, _swin_backbone)
        elif type(m).__name__ in {"Mask2FormerSinePositionEmbedding", "OneFormerSinePositionEmbedding"}:
            _patch(m, _positions if kernels else _sine_position_embedding)
        elif kernels:
            _patch_kernels_only(m)


def _patch_kernels_only(m: _Hf) -> None:
    """Kernels mode: the pixel decoder and its fc1 + ReLU, Mask2Former's heads and masked cross-attention."""
    if type(m).__name__.endswith("PixelDecoderEncoderLayer") and m.activation_fn is F.relu:
        override(m.fc1, _linear_relu)
        m.activation_fn = _identity  # in fc1's GEMM epilogue
    elif type(m).__name__ in {"Mask2FormerPixelDecoder", "OneFormerPixelDecoder"}:
        override(m, _pixel_decoder)
    elif type(m).__name__ == "Mask2FormerMaskPredictor":
        override(m, _mask2former_predictor)
    elif type(m).__name__ == "Mask2FormerMaskedAttentionDecoder":
        _head_state(m.mask_predictor, len(m.layers))
    elif type(m).__name__ == "Mask2FormerMaskedAttentionDecoderLayer":
        override(m.cross_attn, _mha_block_mask)


def _patch_oneformer(model: _Hf, dtype: torch.dtype, *, kernels: bool) -> None:
    qt = model.model.transformer_module.decoder.query_transformer
    for m in qt.modules():
        if isinstance(m, torch.nn.MultiheadAttention) and m._qkv_same_embed_dim:  # noqa: SLF001
            _patch(m, _mha_sdpa)
    keep = kernels  # the masked cross-attention through SDPA
    for m in model.modules():
        if type(m).__name__ == "OneFormerTransformerDecoderLayer":
            _patch(m, _oneformer_layer_keep if keep else _oneformer_layer)
        elif keep and type(m).__name__ == "OneFormerTransformerDecoder":
            override(m, _prediction_heads_keep, "forward_prediction_heads")
            _head_state(m, len(m.layers))
    if dtype != torch.float32:
        half_kv = kernels and dtype == torch.float16  # fp16 cross-attention
        # its memory (src) and memory positions (pos_embed) only feed the fp16 key / value projections: kept fp16
        # (the fp16 sum is the rounded float32 sum of the fp16 values, so the same keys)
        _float32_island(qt, dtype, keep=(0, 3) if half_kv else ())
        if half_kv:
            for layer in qt.decoder.layers:
                m = layer.multihead_attn
                e = m.embed_dim
                m.register_buffer("ff_kv_w", m.in_proj_weight.detach()[e:].half(), persistent=False)
                m.register_buffer("ff_kv_b", m.in_proj_bias.detach()[e:].half(), persistent=False)
                override(m, _mha_cross_half)


class MaskFormer(torch.nn.Module):
    """A transformers Mask2Former / OneFormer network prepared for inference (the modules are patched in place).

    Args:
        model: `Mask2FormerForUniversalSegmentation` or `OneFormerForUniversalSegmentation`, float32, eval mode.
        dtype: Weights and activations (float32, or float16 on CUDA); the OneFormer query transformer stays float32
            (kernels: its cross-attention over the 1/4-scale memory in fp16).
        kernels: Use the `fvm_seg` kernels and fused GEMMs (float16 on CUDA only).
        task_inputs: OneFormer: the task's token ids (CLIP tokenizer, zero-padded to the config's `task_seq_len`).
    """

    task: torch.Tensor
    graphs: SmallShapeGraphs[tuple[torch.Tensor, torch.Tensor]] | None = None  # kernels: one per input shape

    def __init__(
        self, model: _Hf, dtype: torch.dtype, *, kernels: bool, task_inputs: Sequence[int] | None = None
    ) -> None:
        """Patch `model` and cast it to `dtype` (in place; the weights stay shared)."""
        super().__init__()
        self.model, self.ff_dtype, self.kernels = model, dtype, kernels
        self.oneformer = hasattr(model.model, "task_encoder")
        if self.oneformer:
            if not task_inputs:
                msg = "OneFormer needs task_inputs"
                raise ValueError(msg)
            task = torch.zeros((1, model.config.task_seq_len), dtype=torch.long)
            task[0, : len(task_inputs)] = torch.tensor(list(task_inputs))
            self.register_buffer("task", task, persistent=False)
            with torch.no_grad():
                token = model.model.task_encoder(task.float())
            model.model.task_encoder = _TaskToken(token)
        _patch_backbone_and_decoder(model, kernels=kernels)
        model.to(dtype)
        for m in model.modules():
            if isinstance(m, torch.nn.Conv2d):
                m.to(memory_format=torch.channels_last)
        if self.oneformer:
            _patch_oneformer(model, dtype, kernels=kernels)

    def to_device(self, device: torch.device) -> MaskFormer:
        """Place the runner, sharing CUDA Swin QKV weights with its separate fallback projections."""
        if not self.kernels or device.type != "cuda":
            return self.to(device)
        attentions = [m for m in self.model.modules() if hasattr(m, "ff_qkv_w")]
        for a in attentions:
            for projection in (a.q_proj, a.k_proj, a.v_proj):
                projection.weight = None
                if a.ff_qkv_b is not None:
                    projection.bias = None
        self.to(device)
        for a in attentions:
            projections = (a.q_proj, a.k_proj, a.v_proj)
            for projection, weight in zip(projections, a.ff_qkv_w.chunk(3), strict=True):
                projection.weight = torch.nn.Parameter(weight, requires_grad=False)
            if a.ff_qkv_b is not None:
                for projection, bias in zip(projections, a.ff_qkv_b.chunk(3), strict=True):
                    projection.bias = torch.nn.Parameter(bias, requires_grad=False)
        return self

    def use_kernel_libs(self, libs: Sequence[str], device: torch.device) -> None:
        """Run the Swin layers and the pixel decoder's GroupNorms (kernels, fp16 CUDA) on the card's libs.

        `vit_gemm`: the MLP as an fc1 + exact GELU and an fc2 + residual GEMM. `swin_attn`: the 12 x 12 window
        attention with the bias and the shift mask in one kernel (the windows in grid order). `group_silu`:
        channels-last GroupNorm (+ ReLU), `_group_norm_cl`. `cudnn_hacc`: the convs.
        """
        if "group_silu" in libs:
            _group_norms_cl(self.model, device)
        if "cudnn_hacc" in libs:
            from fastforks.kernels import cudnn_hacc  # noqa: PLC0415 - loaded only for the cards that list it

            cudnn_hacc.load(device)
            cudnn_hacc.route_convs(self.model.modules(), exact=True)
        gemm = attn = None
        if "vit_gemm" in libs:
            from fastforks.kernels import vit_gemm  # noqa: PLC0415 - loaded only for the cards that list it

            gemm = vit_gemm.load(device)
        if "swin_attn" in libs:
            from fastforks.kernels import swin_attn  # noqa: PLC0415 - gated lib

            attn = swin_attn
        self.graphs = SmallShapeGraphs(self._run, pixels=GRAPH_PIXELS)
        for m in self.model.modules():
            if type(m).__name__ == "SwinLayer":
                act = m.mlp.activation_fn
                exact = type(act).__name__ == "GELUActivation" or (
                    isinstance(act, torch.nn.GELU) and act.approximate == "none"
                )
                m.ff_gemm, m.ff_attn = (gemm if exact else None), attn

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalised image `[1, 3, H, W]` (sides multiples of 32) -> mask and class logits (model dtype).

        Mask logits are `[1, Q, H/4, W/4]`, class logits `[1, Q, classes + 1]` (the last class is "no object").
        """
        return self._run(x) if self.graphs is None else self.graphs(x)

    def _run(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = x.to(self.ff_dtype).contiguous(memory_format=torch.channels_last)
        kw = {"task_inputs": self.task} if self.oneformer else {}
        o = self.model(pixel_values=x, **kw)
        return o.masks_queries_logits, o.class_queries_logits
