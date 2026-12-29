"""Mask2Former and OneFormer (`net.py`) prepared for inference: `MaskFormer(net, dtype, kernels=..., task_inputs=...)`.

One normalised image, padded to multiples of 32. The modules and weights stay; some of them compute differently:

- Swin layers (one image, any size): LayerNorm + pad + cyclic shift + window partition is one gather through an index
  table (padding reads a zero row: it follows the LayerNorm), window reverse + shift back + crop + residual is the
  inverse gather. Windows are ordered interior first: only the border windows (last window row and column) can mix
  shift regions, so the interior runs SDPA with the relative-position bias alone and only the border windows add the
  shift mask. q / k / v are one GEMM. Index tables are tiny and cached for the last few feature-map sizes.
- OneFormer: the task token of the fixed task is computed once in float32; the query transformer stays float32 inside
  an fp16 model.
- `kernels` (fp16 on CUDA, `fvm_seg`): the Swin LayerNorm + gather and the inverse gather + residual + LayerNorm each
  in one kernel, and the pixel decoder's deformable self-attention after its projections in one kernel that takes each
  query's reference point from its position, softmax and sampling in float32. OneFormer's query-transformer
  cross-attention over the 1/4-scale memory runs its key / value projections and SDPA in fp16 (softmax and sums in
  float32). `group_silu`: the pixel decoder's GroupNorms (+ the ReLU after them) keep the channels-last maps of its
  convolutions (native GroupNorm copies them to NCHW and the next convolution back).
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
import torch.nn.functional as F

from fastforks._core.errors import BackendUnavailableError
from fastforks._core.kernels import note_fallback
from fastforks._core.mlx_cast import to_run_dtype
from fastforks._core.patch import base_type, override
from fastforks._core.upload import capture_uploads_active, retain_for_cuda_graph
from fastforks._optimize.conv_ops import GELU, RELU, lin, linear
from fastforks.kernels import fvm_seg, swin_attn
from fastforks.shared.activations import linear_relu as _linear_relu
from fastforks.shared.cuda_graphs import SmallShapeGraphs
from fastforks.shared.deformable import DeformableAttention
from fastforks.shared.group_norm import group_norm_act
from fastforks.shared.hf_net import attention
from fastforks.shared.hf_net.swin import SwinLayer

from .net import Mask2Former, OneFormer, PackedAttention, PixelDecoderLayer

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["MaskFormer"]

GRAPH_PIXELS = 640**2  # largest input with a CUDA graph where the cache does not time it (Windows)
_Net = Any  # modules: attribute access the type checker cannot follow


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
    if s > 0 and interior < nh * nw and not grid:  # border windows only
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


def _swin_layer(self: _Net, x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """`SwinLayer.forward` (one image): gathers instead of pad / roll / partition, SDPA on the windows."""
    h, w = size
    ws, s = self.window_size, self.shift_size
    b, n, c = x.shape
    if b != 1:
        return base_type(self).forward(self, x, size)
    a = self.attention
    hd = a.head_dim
    nh = c // hd
    t = ws * ws
    ln1, ln2 = self.layernorm_before, self.layernorm_after
    x = x.reshape(n, c)
    fused = self.ff_kernels and x.is_cuda and x.dtype == torch.float16
    whole = fused and (ws, hd) == (swin_attn.WINDOW, swin_attn.HEAD_DIM)  # bias and shift mask in one kernel
    geom = _geom.__wrapped__ if torch.compiler.is_compiling() else _geom  # dynamo warns on lru_cache
    g = geom(h, w, ws, s, x.device, whole)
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
    if whole:  # [1, windows, T, heads, head dim]: the projection's row layout
        o = swin_attn.attention(q[None], k[None], v[None], rpb[0], -(-w // ws), s).view(g.rows, c)
    elif g.mask is None:
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=rpb.expand(g.windows, -1, -1, -1), scale=a.scaling)
    else:
        bm = rpb + to_run_dtype(g.mask[:, None], x.dtype)  # .to: a no-op in the float32 MLX twin
        o = F.scaled_dot_product_attention(q[ni:], k[ni:], v[ni:], attn_mask=bm, scale=a.scaling)
        if ni:  # joined as rows: one copy
            oi = F.scaled_dot_product_attention(
                q[:ni], k[:ni], v[:ni], attn_mask=rpb.expand(ni, -1, -1, -1), scale=a.scaling
            )
            o = torch.cat([oi.transpose(1, 2), o.transpose(1, 2)]).transpose(1, 2)
    if not whole:
        o = o.transpose(1, 2).reshape(g.rows, c)
    o = a.o_proj(o)
    if fused:
        hs, y = x.new_empty((n, c)), x.new_empty((n, c))
        args = (o, g.inv_k, x, ln2.weight, ln2.bias, hs, y, n, c, float(ln2.eps))
        fvm_seg.load(x.device).launch("gather_add_ln_h", *_grid(n, 8), *args)
    else:
        hs = x + o.index_select(0, g.inv)
        y = F.layer_norm(hs, (c,), ln2.weight, ln2.bias, ln2.eps)
    return _swin_mlp(self, y, hs, fused=fused).view(b, n, c)


def _swin_mlp(self: _Net, y: torch.Tensor, hs: torch.Tensor, *, fused: bool) -> torch.Tensor:
    """`hs + mlp(y)`; `fused`: GELU and residual in the GEMM epilogues, written into hs (this layer's own sum)."""
    mlp = self.mlp
    if not (fused and self.ff_gelu):
        return mlp(y) + hs
    hid = lin(y, mlp.fc1.weight, mlp.fc1.bias, act=GELU, exact=self.ff_exact)
    return lin(hid, mlp.fc2.weight, mlp.fc2.bias, hs, out=hs, exact=self.ff_exact)


@functools.lru_cache(maxsize=16)
def _msda_meta(shapes: tuple[tuple[int, int], ...], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    starts = [sum(h * w for h, w in shapes[:i]) for i in range(len(shapes))]
    flat = [v for hw in shapes for v in hw]
    return torch.tensor(flat, dtype=torch.int32, device=device), torch.tensor(starts, dtype=torch.int32, device=device)


def _msda(
    self: _Net, query: torch.Tensor, ref: torch.Tensor, memory: torch.Tensor, shapes: Sequence[tuple[int, int]]
) -> torch.Tensor:
    """The pixel decoder's `DeformableAttention.forward` (self-attention from the cells' centres) as one kernel."""
    if memory.dtype != torch.float16 or not memory.is_cuda:
        note_fallback("fvm_seg", f"deformable attention of {memory.dtype} {memory.device.type} tokens")
        return base_type(self).forward(self, query, ref, memory, shapes)
    b, s, c = memory.shape
    nh, levels, points = self.n_heads, self.n_levels, self.n_points
    value = self.value_proj(memory)
    off = self.sampling_offsets(query)
    logit = self.attention_weights(query)
    sizes, starts = _msda_meta(tuple(shapes), value.device)
    retain_for_cuda_graph(sizes, starts)
    out = torch.empty_like(value)
    n = b * s * nh * (c // nh // 8)
    args = (value, off, logit, sizes, starts, out, b, s, nh, c // nh, levels, points)
    fvm_seg.load(value.device).launch("msda_self_h", *_grid(n, 256), *args)
    return self.output_proj(out)


def _cross_half(self: _Net, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """The query transformer's cross-attention over the 1/4-scale memory: fp16 keys, values and SDPA (sums float32)."""
    e = q.shape[-1]
    q = linear(q, self.in_proj_weight[:e], self.in_proj_bias[:e]).half()
    k, v = linear(k, self.ff_kv_w[:e], self.ff_kv_b[:e]), linear(v, self.ff_kv_w[e:], self.ff_kv_b[e:])
    return linear(attention(q, k, v, self.num_heads).float(), self.out_proj.weight, self.out_proj.bias)


def _group_norm(self: _Net, x: torch.Tensor) -> torch.Tensor:
    return group_norm_act(self, x, self.ff_act)


def _group_norms_cl(net: torch.nn.Module, device: torch.device) -> None:
    """Every affine GroupNorm inside a `Sequential`, with the ReLU after it, as `group_norm_act`."""
    from fastforks.kernels import group_silu  # noqa: PLC0415 - loaded only for the cards that list it

    group_silu.load(device)
    for m in net.modules():
        if isinstance(m, torch.nn.Sequential):
            for i, gn in enumerate(m):
                if isinstance(gn, torch.nn.GroupNorm) and gn.affine:
                    relu = i + 1 < len(m) and isinstance(m[i + 1], torch.nn.ReLU)
                    _patch(gn.float(), _group_norm, ff_act=RELU if relu else 0)
                    if relu:
                        m[i + 1] = torch.nn.Identity()


def _patch(m: _Net, fn: _Net, **attrs: _Net) -> None:
    for k, v in attrs.items():
        setattr(m, k, v)
    override(m, fn)


def _even(m: _Net, what: str, n: int) -> None:
    """The fvm_seg kernels read fp16 pairs (half2): checked on the host instead of misreading odd sizes."""
    if n % 2:
        msg = f"fvm_seg needs an even {what}, {type(m).__name__} has {n}; use mode='portable'"
        raise BackendUnavailableError(msg)


def patch_swin(net: torch.nn.Module, *, kernels: bool) -> None:
    """The Swin layers of `net` through the gathers above (`fvm_seg` with `kernels`).

    `kernels` needs fp16 CUDA inputs at run time (else the torch gathers) and head dims of 8 n (checked here). 12 x 12
    windows with head dim 32 then take the bias and the shift mask in the attention kernel (`swin_attn`). The MLPs
    run with exact sums: the detectors' boxes are more sensitive to them than masks, where they cost 8 %.
    """
    for m in net.modules():
        if isinstance(m, SwinLayer):
            _patch_swin_layer(m, kernels=kernels, exact=True)
            _share_projections(m.attention)


def _share_projections(a: _Net) -> None:
    """The separate q / k / v projections of a patched Swin attention (its fallback) as views of the merged weights."""
    for name, merged in (("weight", a.ff_qkv_w), ("bias", a.ff_qkv_b)):
        if merged is not None:
            for projection, part in zip((a.q_proj, a.k_proj, a.v_proj), merged.chunk(3), strict=True):
                setattr(projection, name, torch.nn.Parameter(part, requires_grad=False))


def _patch_swin_layer(m: _Net, *, kernels: bool, exact: bool = False) -> None:
    a, act = m.attention, m.mlp.activation_fn
    if kernels and a.head_dim % 8:
        msg = f"the Swin kernels need a head dim of 8 n, not {a.head_dim}; use mode='portable'"
        raise BackendUnavailableError(msg)
    gelu = isinstance(act, torch.nn.GELU) and act.approximate == "none"
    qkv_b = [a.q_proj.bias, a.k_proj.bias, a.v_proj.bias]
    bufs = {
        "ff_qkv_w": torch.cat([a.q_proj.weight, a.k_proj.weight, a.v_proj.weight]),
        "ff_qkv_b": torch.cat(qkv_b) if all(v is not None for v in qkv_b) else None,
        "ff_rpb": a.relative_position_bias(),  # [1, heads, T, T], weights only
    }
    for k, v in bufs.items():
        a.register_buffer(k, None if v is None else v.detach(), persistent=False)
    _patch(m, _swin_layer, ff_kernels=kernels, ff_gelu=gelu, ff_exact=exact)


def _patch_layers(net: torch.nn.Module, *, kernels: bool) -> None:
    for m in net.modules():
        if isinstance(m, SwinLayer):
            _patch_swin_layer(m, kernels=kernels)
        elif not kernels:
            continue
        elif isinstance(m, DeformableAttention):
            _even(m, "head dim", m.d_model // m.n_heads)
            override(m, _msda)
        elif isinstance(m, PixelDecoderLayer):
            override(m.fc1, _linear_relu)
            m.activation_fn = torch.nn.Identity()  # in fc1's GEMM epilogue
        elif isinstance(m, PackedAttention):
            m.linear = linear


def _half_memory(transformer: _Net) -> None:
    """The query transformer's memory only feeds the fp16 key / value projections: it stays fp16."""
    transformer.memory_dtype = torch.float16
    for layer in transformer.decoder.layers:
        m = layer.multihead_attn
        e = m.in_proj_weight.shape[1]
        m.register_buffer("ff_kv_w", m.in_proj_weight.detach()[e:].half(), persistent=False)
        m.register_buffer("ff_kv_b", m.in_proj_bias.detach()[e:].half(), persistent=False)
        override(m, _cross_half)


class MaskFormer(torch.nn.Module):
    """A Mask2Former / OneFormer network prepared for inference (the modules are patched in place).

    Args:
        net: The network, float32, eval mode.
        dtype: Weights and activations (float32, or float16 on CUDA); the OneFormer query transformer stays float32
            (kernels: its cross-attention over the 1/4-scale memory in fp16).
        kernels: Use the `fvm_seg` kernels and fused GEMMs (float16 on CUDA only).
        task_inputs: OneFormer: the task's token ids (CLIP tokenizer, zero-padded to the config's `task_seq_len`).
    """

    task: torch.Tensor | None
    graphs: SmallShapeGraphs[tuple[torch.Tensor, torch.Tensor]] | None = None  # kernels: one per input shape

    def __init__(
        self, net: Mask2Former | OneFormer, dtype: torch.dtype, *, kernels: bool, task_inputs: Sequence[int] = ()
    ) -> None:
        """Patch `net` and cast it to `dtype` (in place; the weights stay shared)."""
        super().__init__()
        self.net, self.ff_dtype, self.kernels = net, dtype, kernels
        self.register_buffer("task", None, persistent=False)
        _patch_layers(net, kernels=kernels)
        if isinstance(net, OneFormer):
            self.task = task_token(net, task_inputs).to(dtype)
            decoder = net.model.transformer_module.decoder
            transformer, decoder.query_transformer = decoder.query_transformer, None
            net.to(dtype)
            decoder.query_transformer = transformer  # float32
            if kernels and dtype == torch.float16:
                _half_memory(transformer)
        else:
            net.to(dtype)
        for m in net.modules():
            if isinstance(m, torch.nn.Conv2d):
                m.to(memory_format=torch.channels_last)

    def to_device(self, device: torch.device) -> MaskFormer:
        """Place the runner, sharing CUDA Swin QKV weights with its separate fallback projections."""
        if not self.kernels or device.type != "cuda":
            return self.to(device)
        attentions: list[Any] = [m for m in self.net.modules() if hasattr(m, "ff_qkv_w")]
        for a in attentions:
            for projection in (a.q_proj, a.k_proj, a.v_proj):
                projection.weight = None
                if a.ff_qkv_b is not None:
                    projection.bias = None
        self.to(device)
        for a in attentions:
            _share_projections(a)
        return self

    def use_kernel_libs(self, libs: Sequence[str], device: torch.device) -> None:
        """Run the convs (`cudnn_hacc`) and the pixel decoder's GroupNorms + ReLU (`group_silu`) on the card's libs."""
        if "group_silu" in libs:
            _group_norms_cl(self.net, device)
        if "cudnn_hacc" in libs:
            from fastforks.kernels import cudnn_hacc  # noqa: PLC0415 - loaded only for the cards that list it

            cudnn_hacc.load(device)
            cudnn_hacc.route_convs(self.net.modules(), exact=True)
        self.graphs = SmallShapeGraphs(self._run, pixels=GRAPH_PIXELS)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalised image `[1, 3, H, W]` (sides multiples of 32) -> mask and class logits (model dtype).

        Mask logits are `[1, Q, H/4, W/4]`, class logits `[1, Q, classes + 1]` (the last class is "no object").
        """
        return self._run(x) if self.graphs is None else self.graphs(x)

    def _run(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = x.to(self.ff_dtype).contiguous(memory_format=torch.channels_last)
        return self.net(x) if self.task is None else self.net(x, self.task)


def task_token(net: OneFormer, ids: Sequence[int]) -> torch.Tensor:
    """OneFormer's token `[1, C]` of a task's token ids, float32."""
    if not ids:
        msg = "OneFormer needs task_inputs"
        raise ValueError(msg)
    task = torch.zeros(1, net.config.task_seq_len)
    task[0, : len(ids)] = torch.tensor(list(ids), dtype=torch.float32)
    with torch.no_grad():
        return net.model.task_encoder(task)  # ty: ignore[call-non-callable]
