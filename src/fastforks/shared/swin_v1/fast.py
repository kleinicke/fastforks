"""`fast(backbone)`: inference forwards of the Swin v1 layers and blocks with fewer memory passes.

Upstream's block pads the normalised tokens, rolls them (two passes, one per dim), partitions them into windows (a
copy) and reverses all three after the attention (three more copies and a crop). Here one gather takes the tokens
straight into the shifted, padded window order (the padding rows are zeroed in place, as upstream's zero padding)
and one gather takes the attention output back to image order. The shifted-window mask, the gather indices and the
relative position bias are built once per size. The mask is added to the bias once per call for one image's windows,
not for the whole batch: a batch of images runs one attention call per image, each against that `[nW, nH, N, N]`
mask (upstream materialises it `[B * nW, nH, N, N]`, 100 MB per stage-1 block of BEN2's five 512 x 512 crops).

The token stream also stays contiguous: upstream's `flatten(2).transpose(1, 2)` patch tokens made every stage-1
residual add and LayerNorm read a transposed tensor.

With `norm` (the `window_norm` kernels, fp16 CUDA): a block normalises straight into its zero-padded (and, shifted,
rolled) windows and adds the window-ordered attention output to the residual inside its second LayerNorm (no gathers;
a build without the shifted kernels keeps the gathers of the shifted blocks). The patch embedding's, patch merging's
and stage outputs' LayerNorms run on `window_norm.layer_norm` too.

With `attn` (the `swin_attn` kernel; fp16 CUDA, 12 x 12 windows, head dim 32): the window attention reads the bias table
and computes the shift mask itself, so no `bias + mask` sum is materialised (fp32 accumulation, as SDPA's).

The values are upstream's up to the order of the floating-point sums (the same SDPA call on the same windows).
"""

from __future__ import annotations

import contextlib
import functools
import sys
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from fastforks._core.patch import base_type, override
from fastforks._core.upload import capture_uploads_active, retain_for_cuda_graph
from fastforks.shared import sdpa

if TYPE_CHECKING:
    from types import ModuleType

    from fastforks.kernels import vit_gemm

__all__ = ["fast"]

_INFERENCE_ONLY = "swin_v1.fast is inference only (run it under torch.inference_mode or torch.no_grad)"
_GEOMETRY_GENERATION = object()


def fast(
    backbone: Any,  # noqa: ANN401 - the vendored SwinTransformer
    *,
    sdpa_auto: str | None = None,
    gemm: vit_gemm.VitGemm | None = None,
    norm: ModuleType | None = None,
    attn: ModuleType | None = None,
) -> None:
    """Swap the layer and block forwards of `backbone` (in place) for the gather-based ones.

    Args:
        backbone: A `SwinTransformer`.
        sdpa_auto: The window attention's own `fastforks.shared.sdpa` priority list under `FASTFORKS_SDPA=auto`
            (`Runner.sdpa_auto`, for a model whose other attention keeps the runner's order); None: the runner's.
        gemm: the fp16 blocks' GEMMs on `vit_gemm` (fp16 accumulation, as cuBLAS under `fp16_accumulate`): qkv and
            projection with the bias in the epilogue (BiRefNet 1080p: 11.7 -> 10.0 ms), the MLP as fc1 with the GELU
            in its epilogue and fc2 adding the residual in place. None: the modules'.
        norm: `fastforks.kernels.window_norm` for the fp16 LayerNorms (fused with the window layout and the attention
            residual add). None: the modules' LayerNorms.
        attn: `fastforks.kernels.swin_attn` for the window attention where it applies. None: SDPA.
    """
    if norm is not None:  # the LayerNorms outside the blocks
        embed, merges = getattr(backbone.patch_embed, "norm", None), [layer.downsample for layer in backbone.layers]
        outs = [getattr(backbone, f"norm{i}", None) for i in getattr(backbone, "out_indices", ())]
        for m in (embed, *(getattr(d, "norm", None) for d in merges), *outs):
            if isinstance(m, torch.nn.LayerNorm) and m.weight is not None and m.bias is not None:
                override(m, _norm_forward)
                m._fast_norm = norm  # noqa: SLF001
                m._fast_affine = None  # noqa: SLF001 - fp32 (weight, bias, eps), on the first call
    for layer in backbone.layers:
        override(layer, _layer_forward)
        for blk in layer.blocks:
            override(blk, _block_forward)
            blk._fast_sdpa = sdpa_auto  # noqa: SLF001
            blk._fast_attn = attn  # noqa: SLF001
            blk.attn._fast_bias = None  # noqa: SLF001 - its cached [nH, N, N] bias
            act = blk.mlp.act
            exact_gelu = isinstance(act, torch.nn.GELU) and act.approximate == "none"
            blk._fast_gemm = gemm if exact_gelu else None  # noqa: SLF001
            blk._fast_norm = norm  # noqa: SLF001
            blk._fast_affine = None  # noqa: SLF001 - fp32 (weight, bias, eps) of norm1 / norm2, on the first call


class _Geometry:
    """Window order of an `h` x `w` map: gather indices both ways, padding rows and the shifted-window mask."""

    def __init__(self, h: int, w: int, window: int, shift: int, device: torch.device, dtype: torch.dtype) -> None:  # noqa: PLR0913, PLR0917
        # integer bookkeeping on the CPU, then one copy each: on the GPU its tiny kernels and the syncs of
        # `torch.where(cond)` cost ~15 ms per geometry at each new image size (birefnet: 10 geometries per size)
        cpu = torch.device("cpu")
        hp, wp = -(-h // window) * window, -(-w // window) * window
        y = torch.arange(hp, device=cpu)[:, None].expand(hp, wp)
        x = torch.arange(wp, device=cpu)[None, :].expand(hp, wp)
        if shift:  # the token at rolled position (y, x) came from (y + shift, x + shift)
            y, x = (y + shift) % hp, (x + shift) % wp
        part = lambda t: t.reshape(hp // window, window, wp // window, window).permute(0, 2, 1, 3).reshape(-1)  # noqa: E731
        y, x = part(y), part(x)
        real = (y < h) & (x < w)
        to_windows = torch.where(real, y * w + x, 0)  # [nW * N] -> source token (0 for padding)
        to_image = torch.empty(h * w, dtype=torch.long, device=cpu)
        to_image[to_windows[real]] = torch.where(real)[0]
        self.to_windows = to_windows.to(device)
        self.padding = torch.where(~real)[0].to(device)  # window rows that upstream pads with zeros
        self.to_image = to_image.to(device)
        self.windows = (hp // window) * (wp // window)
        self.grid_w = wp // window  # windows per row
        self.mask = None
        if shift:  # upstream's -inf mask of BasicLayer.forward, by region label
            ry = (torch.arange(hp, device=cpu) >= hp - window).long() + (torch.arange(hp, device=cpu) >= hp - shift)
            rx = (torch.arange(wp, device=cpu) >= wp - window).long() + (torch.arange(wp, device=cpu) >= wp - shift)
            label = part(3 * ry[:, None].expand(hp, wp) + rx[None, :].expand(hp, wp)).view(self.windows, -1).to(device)
            self.mask = torch.zeros(label.shape + label.shape[-1:], device=device, dtype=dtype).masked_fill_(
                label[:, None, :] != label[:, :, None], float("-inf")
            )[:, None]  # [nW, 1, N, N]
        self.capture_inputs: tuple[torch.Tensor, ...] = (self.to_windows, self.to_image)
        if self.padding.numel():
            self.capture_inputs += (self.padding,)
        if self.mask is not None:
            self.capture_inputs += (self.mask,)


@functools.lru_cache(maxsize=32)
def _geometry(h: int, w: int, window: int, shift: int, device: torch.device, dtype: torch.dtype) -> _Geometry:  # noqa: PLR0913, PLR0917
    # Public CUDA calls share a lock, but another device or low-level caller can still miss this LRU.
    # Stop a concurrent eviction from making recording build host tables and upload them inside the graph.
    if sys.platform == "linux" and device.type == "cuda" and capture_uploads_active():
        msg = "Swin geometry was evicted before CUDA graph recording"
        raise RuntimeError(msg)
    global _GEOMETRY_GENERATION  # noqa: PLW0603 - only misses advance the cache-generation stamp
    geometry = _Geometry(h, w, window, shift, device, dtype)
    _GEOMETRY_GENERATION = object()
    return geometry


def geometry_stamp() -> tuple[object, int]:
    """A conservative change detector for a just-warmed window cache, including an explicit clear."""
    return _GEOMETRY_GENERATION, _geometry.cache_info().currsize


def _layer_forward(self: Any, x: torch.Tensor, H: int, W: int) -> tuple:  # noqa: ANN401, N803 - a BasicLayer; upstream's names
    x = x.contiguous()
    for blk in self.blocks:
        blk.H, blk.W = H, W
        x = blk(x, None)
    if self.downsample is not None:
        return x, H, W, self.downsample(x, H, W), (H + 1) // 2, (W + 1) // 2
    return x, H, W, x, H, W


def _bias(attn: Any, dtype: torch.dtype) -> torch.Tensor:  # noqa: ANN401 - a WindowAttention
    b = attn._fast_bias  # noqa: SLF001
    if b is None or b.dtype != dtype:
        n = attn.relative_position_index.shape[0]
        b = attn.relative_position_bias_table[attn.relative_position_index.view(-1)].view(n, n, -1)
        b = b.permute(2, 0, 1).to(dtype).contiguous()
        attn._fast_bias = b  # noqa: SLF001
    return b


def _block_forward(self: Any, x: torch.Tensor, mask_matrix: object = None) -> torch.Tensor:  # noqa: ANN401 - a SwinTransformerBlock
    del mask_matrix  # the geometry's
    if torch.is_grad_enabled():
        raise RuntimeError(_INFERENCE_ONLY)
    b, _, c = x.shape
    g = _geometry(self.H, self.W, self.window_size, self.shift_size, x.device, x.dtype)
    attn, heads, n, ws = self.attn, self.attn.num_heads, self.window_size**2, self.window_size
    gemm = self._fast_gemm if x.dtype == torch.float16 else None
    wn = self._fast_norm
    if wn is not None and not (x.dtype == torch.float16 and x.is_cuda and x.is_contiguous() and wn.supported(c)):
        wn = None
    affine = None if wn is None else _affine(self)
    # an older build without the shifted kernels: the shifted blocks keep the gathers
    fused = wn is not None and affine is not None and (not self.shift_size or wn.shifts(x.device))
    if fused:  # LayerNorm straight into the zero-padded (rolled) windows
        t = wn.layer_norm_windows(x.view(b, self.H, self.W, c), affine[0], ws, shift=self.shift_size).view(b, -1, c)
    else:
        t = self.norm1(x).index_select(1, g.to_windows)  # [B, nW * N, C]
        if g.padding.numel():
            t.index_fill_(1, g.padding, 0)
    qkv = attn.qkv(t) if gemm is None else gemm.gemm(t, attn.qkv.weight, attn.qkv.bias)
    q, k, v = qkv.view(b, g.windows, n, 3, heads, c // heads).permute(3, 0, 1, 4, 2, 5).unbind(0)
    del t, qkv
    bias = _bias(attn, q.dtype)
    # A replay still reads these addresses if other image sizes evict this geometry.
    retain_for_cuda_graph(*g.capture_inputs, bias)
    fa = self._fast_attn
    if fa is not None and fa.supported(q, k, v):
        o = fa.attention(q, k, v, bias, g.grid_w, self.shift_size)
    else:
        with contextlib.nullcontext() if self._fast_sdpa is None else sdpa.policy(x.device, self._fast_sdpa):
            o = _attention(q, k, v, bias[None], g.mask)
    del q, k, v
    o = o.reshape(b, g.windows * n, c)  # o: [.., N, nH, Dh], the fused kernels' output layout
    o = attn.proj(o) if gemm is None else gemm.gemm(o, attn.proj.weight, attn.proj.bias)
    if wn is not None and affine is not None:  # x + attention, and norm2 of it, in one pass
        x4 = x.view(b, self.H, self.W, c)
        if fused:
            r, window, shift = o.view(-1, ws, ws, c), ws, self.shift_size
        else:
            r, window, shift = o.index_select(1, g.to_image).view(x4.shape), 0, 0
        s, y = wn.add_layer_norm(x4, r, affine[1], window=window, shift=shift)
        x, y = s.view(x.shape), y.view(x.shape)
    else:
        x = x + o.index_select(1, g.to_image)
        y = self.norm2(x)
    del o
    mlp = self.mlp
    if gemm is None:
        return x + mlp(y)
    h = gemm.gemm(y, mlp.fc1.weight, mlp.fc1.bias, gelu=True)
    return gemm.gemm(h, mlp.fc2.weight, mlp.fc2.bias, res=x, out=x)  # x: this block's own sum


def _norm_forward(self: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - a LayerNorm
    """`window_norm.layer_norm` of fp16 CUDA tokens (contiguous, as `F.layer_norm` makes them); else the module's."""
    wn, c = self._fast_norm, x.shape[-1]
    if x.dtype == torch.float16 and x.is_cuda and x.numel() and wn.supported(c) and self.normalized_shape == (c,):
        x = x.contiguous()
        if x.data_ptr() % 16 == 0:
            a = self._fast_affine
            if a is None:
                a = self._fast_affine = (self.weight.float().contiguous(), self.bias.float().contiguous(), self.eps)
            return wn.layer_norm(x, a)
    return base_type(self).forward(self, x)


def _affine(blk: Any) -> tuple[tuple[torch.Tensor, torch.Tensor, float], ...] | None:  # noqa: ANN401 - a SwinTransformerBlock
    """`window_norm`'s fp32 (weight, bias, eps) of `norm1` and `norm2` (None: a norm without affine parameters)."""
    a = blk._fast_affine  # noqa: SLF001
    if a is None:
        norms = (blk.norm1, blk.norm2)
        if not all(isinstance(m, torch.nn.LayerNorm) and m.weight is not None and m.bias is not None for m in norms):
            blk._fast_norm = None  # noqa: SLF001
            return None
        a = tuple((m.weight.float().contiguous(), m.bias.float().contiguous(), m.eps) for m in norms)
        blk._fast_affine = a  # noqa: SLF001
    return a


def _attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor, mask: torch.Tensor | None
) -> torch.Tensor:
    """`[B, nW, N, nH, Dh]` (a view) of the window attention of `[B, nW, nH, N, Dh]` q, k, v."""
    b = q.shape[0]
    if mask is None or b == 1:  # one call: the bias (+ one image's mask) broadcast over the windows
        add = bias if mask is None else bias + mask
        q, k, v = q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=add.expand(q.shape[0], -1, -1, -1))
        return o.transpose(1, 2).unflatten(0, (b, -1))
    add = bias + mask  # one call per image against one image's [nW, nH, N, N] mask
    o = q.new_empty((*q.shape[:2], q.shape[3], q.shape[2], q.shape[4]))
    for i in range(b):
        o[i] = F.scaled_dot_product_attention(q[i], k[i], v[i], attn_mask=add).transpose(1, 2)
    return o
