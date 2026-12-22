"""SwinIR runners: the network of JingyunLiang/SwinIR and `main_test_swinir.py`'s call (mirror padding, `model(lq)`).

`main_test_swinir.py` pads the input by mirroring (`cat(x, flip(x))`) to the next multiple of the window size plus one
window when it is already a multiple; `pad` does the same. Upstream's blocks rebuild the shifted-window mask on the CPU
for every size but the training one, and gather the relative position bias on every call; here the mask is made on the
device once per size and the bias once at load, and the window attention is one `scaled_dot_product_attention` with
the head dimension (30) zero-padded to 32 in the weights so the fused kernel runs (`fastforks.shared.swin_sr`:
unpadded, SDPA's math path takes 2.1 GB and 5x the time per block at 520 x 520). `PatchEmbed` returns contiguous
tokens (upstream: a transposed view, which made every residual add strided). The input mean is a buffer (upstream: a
plain attribute, `type_as` per call).

float16: the last residual group's output exceeds the float16 range (113 520 on the golden image, SwinIR-M x4), so its
final conv and its skip input are divided by `_LAST_SCALE`; only the LayerNorm `norm` reads it, its `eps` divided by
the square (exact).
"""

from __future__ import annotations

import math
import re
import warnings
from functools import partial
from typing import TYPE_CHECKING, Any

import torch

from fastforks._core.checkpoint import load_strict
from fastforks._core.errors import WeightsError
from fastforks._core.half import fp16_accumulate
from fastforks._core.patch import is_base, override
from fastforks._core.tracing import in_onnx_export
from fastforks.kernels import cudnn_hacc, sr_norm
from fastforks.kernels.shift_windows import rearrange, reverse_residual
from fastforks.restoration._runner import Crop, Forward, Runner
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import TunableUpscaler
from fastforks.shared.sr_layer_norm import fast_layer_norm, padded_layer_norm
from fastforks.shared.swin_sr import (
    checkpoint_upsampler,
    pad_heads,
    patch_embed,
    patch_unembed,
    relative_bias,
    shift_mask,
    shifted_window_regions,
    stripe_pixelshuffle,
    token_attention,
    window_attention,
)
from fastforks.shared.swin_sr.fused_mlp import attach, residual_mlp_
from fastforks.shared.swin_sr.fused_upsample import fuse_pixelshuffle
from fastforks.shared.swin_sr.window_tiles import WINDOW_STREAM_BYTES, can_stream, window_tiles

from .net import SwinIR
from .net.network_swinir import RSTB, PatchEmbed, PatchUnEmbed, SwinTransformerBlock, WindowAttention
from .params import Params

if TYPE_CHECKING:
    from collections.abc import Mapping

    from fastforks.restoration._runner import Context


class _NoMask:
    """An unshifted block's mask: upstream's is all zeros and gets `.to(device)`; here attention runs without one."""

    def to(self, *_: object) -> None:
        return None


_NO_MASK = _NoMask()
_COMPACT_MASK_MIN_WINDOWS = 512  # fixed: window count from which per-token mask labels beat a dense mask


def _mask(m: SwinTransformerBlock, x_size: tuple[int, int]) -> torch.Tensor | _NoMask:
    """`SwinTransformerBlock.calculate_mask` made on the device, once per size (upstream: all zeros if unshifted)."""
    if not m.shift_size:
        return _NO_MASK
    h, w = x_size
    window, shift = m.window_size, m.shift_size
    weight = m.norm1.weight
    if (
        weight.is_cuda
        and weight.dtype == torch.float16
        and (h // window) * (w // window) >= _COMPACT_MASK_MIN_WINDOWS
        and not torch.is_grad_enabled()
        and not (torch.compiler.is_compiling() or torch.jit.is_tracing() or in_onnx_export())
    ):
        return shifted_window_regions(h, w, window, shift, weight.device)
    return shift_mask(h, w, window, shift, weight.device, dtype=weight.dtype)


def _attention(m: WindowAttention, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """`WindowAttention.forward` with the bias gathered at load and one SDPA call."""
    return window_attention(x, m.qkv, m.proj, heads=m.num_heads, scale=m.scale, bias=m.bias, mask=mask)  # ty: ignore[invalid-argument-type]


_LAST_SCALE = 64.0  # fixed: float16 headroom of the last group's residual sum, not an upstream parameter
_TAIL_TILE_BYTES = 64 * 1024**2


def _upsample_nearest_strips(m: SwinIR, x: torch.Tensor) -> torch.Tensor:
    """Run the independent nearest and convolution tail with two low-resolution halo rows."""
    b, c, h, w = x.shape
    scale = m.upscale
    rows = max(1, _TAIL_TILE_BYTES // (b * c * scale**2 * w * x.element_size()))
    if rows >= h or torch.compiler.is_compiling() or torch.jit.is_tracing() or torch.is_grad_enabled():
        return SwinIR.upsample_nearest(m, x)

    out = x.new_empty((b, m.conv_last.out_channels, scale * h, scale * w))
    for start in range(0, h, rows):
        end = min(start + rows, h)
        first, last = max(0, start - 2), min(h, end + 2)
        tile = SwinIR.upsample_nearest(m, x[..., first:last, :])
        out[..., scale * start : scale * end, :].copy_(tile[..., scale * (start - first) : scale * (end - first), :])
    return out


def _rstb_scaled(m: RSTB, x: torch.Tensor, x_size: tuple[int, int]) -> torch.Tensor:
    """`RSTB.forward` / `_LAST_SCALE` (the final conv's weights are divided at load)."""
    return m.patch_embed(m.conv(m.patch_unembed(m.residual_group(x, x_size), x_size))) + x / _LAST_SCALE


class Portable(TunableUpscaler[SwinIR], Runner):
    """Plain PyTorch in the card's dtype."""

    dtypes = ("float32", "float16", "bfloat16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network, gather the relative position biases, pad the heads, cache the masks per size."""
        super().__init__(ctx)
        p = ctx.params
        self.net = _network(ctx)
        if ctx.device.type == "cuda" and ctx.dtype == "float16" and p.upsampler == "nearest+conv":
            override(self.net, _upsample_nearest_strips, "upsample_nearest")
        for m in self.net.modules():
            if isinstance(m, WindowAttention):
                table, index = m.relative_position_bias_table, m.relative_position_index
                m.register_buffer("bias", relative_bias(table, index))  # ty: ignore[invalid-argument-type]
                del m.relative_position_bias_table, m.relative_position_index
                pad_heads(m.qkv, m.proj, m.num_heads)
                override(m, _attention)
            elif isinstance(m, SwinTransformerBlock):
                override(m, _mask, "calculate_mask")
            elif isinstance(m, PatchEmbed):
                override(m, patch_embed)
            elif isinstance(m, PatchUnEmbed):
                override(m, patch_unembed)
        mean = self.net.mean
        del self.net.mean
        self.net.register_buffer("mean", mean, persistent=False)
        if mlx_wrap.run_dtype(ctx) == "float16":
            last = self.net.layers[-1]
            *_, conv = (c for c in last.modules() if isinstance(c, torch.nn.Conv2d))  # its `conv` (3conv: the last)
            with torch.no_grad():
                conv.weight.div_(_LAST_SCALE)
                if conv.bias is not None:
                    conv.bias.div_(_LAST_SCALE)
            override(last, _rstb_scaled)
            self.net.norm.eps /= _LAST_SCALE**2  # LayerNorm(x / k, eps / k²) = LayerNorm(x, eps)
        self.net.eval().to(ctx.device, getattr(torch, ctx.dtype))
        if ctx.device.type == "cuda" and ctx.dtype == "float16":
            # channels-last weights: cuDNN's fp16 convolutions skip the NCHW<->NHWC conversion around each conv
            # (256x256 x4 portable 167.3 -> 163.0 ms and 417 -> 368 MB, kernels unchanged; RTX 5060 Ti, Windows)
            self.net.to(memory_format=torch.channels_last)

    def pad(self, x: torch.Tensor) -> tuple[torch.Tensor, Crop]:
        """`main_test_swinir.py`: mirror-pad bottom / right to `(size // window + 1) * window`."""
        h, w = x.shape[-2:]
        win = self.ctx.params.window
        x = torch.cat([x, x.flip(2)], 2)[:, :, : (h // win + 1) * win]
        x = torch.cat([x, x.flip(3)], 3)[:, :, :, : (w // win + 1) * win]
        return x, Crop(0, 0, h, w)

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """The upscaled batch."""
        return {"image": self._net(image.to(getattr(torch, self.ctx.dtype)))}

    def module(self) -> torch.nn.Module:
        """The network in the card's dtype."""
        dtype = getattr(torch, self.ctx.dtype)
        return Forward(self.net, lambda net, image: net(image.to(dtype)))


def _transform_window(m: SwinTransformerBlock, raw: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    attn = m.attn
    attended = window_attention(
        m.norm1(raw), attn.qkv, attn.proj, heads=attn.num_heads, scale=attn.scale, bias=bias, mask=None
    )
    raw.add_(m.drop_path(attended))
    return residual_mlp_(m, raw)


def _window_block(m: SwinTransformerBlock, x: torch.Tensor, x_size: tuple[int, int]) -> torch.Tensor:
    """Complete attention and the MLP before scattering each group of windows."""
    if token_attention.attached(m):
        if token_attention.bands(m, x, x_size):  # large images, into the norm's buffer (2026-12-21_large_token.md)
            normalized = m.norm1(x)
            return residual_mlp_(m, token_attention.residual_attention(m, normalized, x, x_size, into=normalized))
        wide = x.shape[-1] in sr_norm.PADDED and isinstance(m.norm1, torch.nn.LayerNorm)
        normalized = padded_layer_norm(m.norm1, x) if wide else m.norm1(x)  # 16-byte rows for the QKV GEMM
        attended = token_attention.residual_attention(m, normalized, x, x_size, residual=False)
        del normalized  # `x + attended` in the MLP kernel (results/2026-12-22_mlp_residual.md)
        return residual_mlp_(m, x, add=attended)
    if x.numel() * x.element_size() >= WINDOW_STREAM_BYTES and can_stream(x, x_size, m.window_size):
        bias: torch.Tensor = m.attn.bias  # ty: ignore[invalid-assignment]
        return window_tiles(
            x,
            x_size,
            window=m.window_size,
            shift=m.shift_size,
            qkv_width=m.attn.qkv.out_features,
            bias=bias,
            transform=partial(_transform_window, m),
        )
    mask = None if not m.shift_size else m.attn_mask if m.input_resolution == x_size else m.calculate_mask(x_size)
    windows = rearrange(m.norm1(x), x_size, m.window_size, m.shift_size)
    attended = m.attn(windows, mask=mask)
    del windows
    x = reverse_residual(attended, x, None, x_size, window=m.window_size, shift=m.shift_size)
    del attended
    return residual_mlp_(m, x)


class Kernels(Portable):
    """float16, fp16-accumulate GEMMs and convolutions (`cudnn_hacc`)."""

    module = Runner.module  # fp16-accumulate convolutions are cuDNN plans, not exportable operators

    def __init__(self, ctx: Context) -> None:
        """Build the network and route its convolutions through `cudnn_hacc`."""
        super().__init__(ctx)
        self._capture_after = cudnn_hacc.capture_after()
        cudnn_hacc.load(ctx.device)
        fast_layer_norm(self.net, ctx.device)
        for m in self.net.modules():
            if isinstance(m, SwinTransformerBlock):
                override(m, _window_block)
                attach(m)
                token_attention.attach(m)
            if is_base(m, torch.nn.Conv2d):
                override(m, cudnn_hacc.module_conv)
        fuse_pixelshuffle(self.net)
        if self.net.upsampler == "pixelshuffle":
            stripe_pixelshuffle(self.net, self.net.upscale)

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """The upscaled batch."""
        with fp16_accumulate():
            return {"image": self._net(image.to(torch.float16))}


def _skeleton(p: Params) -> SwinIR:
    """The network of `p` without weights."""
    with warnings.catch_warnings():  # upstream's torch.meshgrid without `indexing` ("ij", the default) warns
        warnings.filterwarnings("ignore", "torch.meshgrid", UserWarning)
        return SwinIR(
            upscale=p.scale, in_chans=3, img_size=p.img_size, window_size=p.window, img_range=1.0,
            depths=list(p.depths), embed_dim=p.embed_dim, num_heads=list(p.heads), mlp_ratio=2,
            upsampler=p.upsampler, resi_connection=p.resi_connection,
        )  # fmt: skip


def _network(ctx: Context) -> SwinIR:
    """The upstream network with the checkpoint (float32, CPU)."""
    net = _skeleton(ctx.params)
    load_strict(net, ctx.state_dict(key=ctx.params.key), f"{ctx.variant.ref} checkpoint")
    return net.eval()


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable)}

_BLOCK = re.compile(r"layers\.(\d+)\.residual_group\.blocks\.(\d+)\.")


def from_checkpoint(sd: Mapping[str, torch.Tensor]) -> tuple[str, dict[str, Any], dict[str, Any]] | None:
    """`load(path)`: a SwinIR state dict as a variant and its params (size, depths, heads, upsampler); same keys."""
    blocks = [(int(m.group(1)), int(m.group(2))) for k in sd if (m := _BLOCK.match(k))]
    if "conv_first.weight" not in sd or not blocks or any(".overlap_attn." in k or ".logit_scale" in k for k in sd):
        return None  # HAT's / Swin2SR's keys
    layers = 1 + max(i for i, _ in blocks)
    depths = tuple(1 + max(j for i, j in blocks if i == n) for n in range(layers))
    tables = [sd[f"layers.{n}.residual_group.blocks.0.attn.relative_position_bias_table"] for n in range(layers)]
    embed_dim = sd["conv_first.weight"].shape[0]
    window = (math.isqrt(tables[0].shape[0]) + 1) // 2
    mask = sd.get("layers.0.residual_group.blocks.1.attn_mask")
    up = checkpoint_upsampler(sd)
    problems = []
    if sd["conv_first.weight"].shape[1] != 3:  # noqa: PLR2004 - RGB
        problems.append("not 3 input channels")
    if up is None:
        problems.append("no upsampler (denoising / JPEG models)")
    if "absolute_pos_embed" in sd:
        problems.append("absolute position embedding")
    if sd["layers.0.residual_group.blocks.0.mlp.fc1.weight"].shape[0] != 2 * embed_dim:
        problems.append("an MLP ratio other than 2")
    if problems:
        msg = f"SwinIR checkpoint with {', '.join(problems)}: not supported"
        raise WeightsError(msg)
    upsampler, scale = up  # ty: ignore[not-iterable]
    params = {
        "scale": scale,
        "embed_dim": embed_dim,
        "depths": depths,
        "heads": tuple(t.shape[1] for t in tables),
        "upsampler": upsampler,
        "resi_connection": "3conv" if "layers.0.conv.0.weight" in sd else "1conv",
        "img_size": 64 if mask is None else math.isqrt(mask.shape[0]) * window,
        "window": window,
    }
    base = "swinir-m-x4-real" if upsampler == "nearest+conv" else "swinir-m-x2" if scale == 2 else "swinir-m-x4"  # noqa: PLR2004
    return base, params, dict(sd)
