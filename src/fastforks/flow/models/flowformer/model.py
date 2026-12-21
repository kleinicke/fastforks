"""FlowFormer Small runners using the pinned upstream inference architecture."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F

from fastforks._core import mps
from fastforks._core.checkpoint import check_fits
from fastforks._core.memory import fits_free_memory
from fastforks._core.patch import base_type, override
from fastforks._core.tracing import in_onnx_export
from fastforks._core.volume_ops import corr_windows
from fastforks.flow._runner import Forward, Runner
from fastforks.kernels import fastbb, flow_upsample, raft_flow
from fastforks.shared import libnet, mlx_wrap
from fastforks.shared.cuda_graphs import SmallShapeGraphs, TunablePairGraph
from fastforks.shared.cuda_softmax import softmax_rows_
from fastforks.shared.instance_norm import RELU, instance_norm, is_in_resblock, resblock_forward

from .params import Params

if TYPE_CHECKING:
    from fastforks.flow._runner import Context

    from .net.FlowFormer.LatentCostFormer.attention import BroadMultiHeadAttention, MultiHeadAttention
    from .net.FlowFormer.LatentCostFormer.cnn import BasicEncoder
    from .net.FlowFormer.LatentCostFormer.decoder import MemoryDecoder
    from .net.FlowFormer.LatentCostFormer.encoder import CostPerceiverEncoder, MemoryEncoder, PatchEmbed
    from .net.FlowFormer.LatentCostFormer.gma import Aggregate, Attention
    from .net.FlowFormer.LatentCostFormer.gru import BasicMotionEncoder, GMAUpdateBlock, SepConvGRU

    class _FusedGRU(SepConvGRU):
        """A `SepConvGRU` after `fuse()`: z and r of each direction in one conv."""

        convzr1: torch.nn.Conv2d
        convzr2: torch.nn.Conv2d


RADIUS = 4  # fixed: upstream's `encode_flow_token` window: (2 r + 1)^2 = 81 costs per pixel
LOOKUP_PIXELS = 8192  # fixed: the window lookup gathers 100 feature vectors per pixel for this many pixels at a time
# fixed: keep this many bytes of CUDA GMA attention, recomputing the remaining query rows with fused attention.
GMA_CUDA_MATRIX_BYTES = 512 << 20
GMA_MATRIX_BYTES = 1 << 30  # fixed: MLX GMA matrix cutoff, with float32 scores
_ENCODER_PIXELS = 512 << 10  # fixed: split large feature batches before their full-resolution activation peak
_ENCODER_BATCH = 2  # fixed: the two feature images at the measured working-set size


def _forward(net: torch.nn.Module, image1: torch.Tensor, image2: torch.Tensor, *, fp16: bool) -> torch.Tensor:
    """Use upstream operations, with optional autocast confined to the network."""
    with torch.autocast(image1.device.type, torch.float16, enabled=fp16):
        return net(image1, image2)[0]


class Portable(TunablePairGraph, Runner):
    """Upstream inference with torch-only reshape helpers; on MPS without the all-pairs volume (`_defer_volume`)."""

    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Load the released Small checkpoint strictly."""
        super().__init__(ctx)
        libnet.timm()
        from .net.FlowFormer.LatentCostFormer.transformer import FlowFormer  # noqa: PLC0415 - optional timm

        self.net = FlowFormer(ctx.params)
        state = ctx.state_dict()
        check_fits(self.net.state_dict(), state, f"{ctx.variant.ref} checkpoint")
        self.net.load_state_dict(state)
        self.net.eval().to(ctx.device)
        self.net.memory_decoder.update_block.gru.fuse()
        self.fp16 = ctx.dtype == "float16"
        self.deferred = ctx.device.type == "mps"  # the volume's memory-bound forms (`_defer_volume`)
        if ctx.device.type == "mps":
            # 1080 x 1920 on a 16 GB Mac: upstream's volume and its patch embeddings are single 8 and 16 GiB buffers
            _defer_volume(self.net)
            override(self.net.memory_decoder, _windows, "encode_flow_token")  # the gather in pixel blocks

    def __call__(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return the full-resolution flow, excluding upstream's low-resolution auxiliary flow."""
        if not self.deferred and image1.is_cuda and not in_onnx_export() and not torch.compiler.is_compiling():
            cells = (image1.shape[-2] // 8) * (image1.shape[-1] // 8)
            # The float32 volume and its patch embeddings (twice its size) won't fit: the memory-bound forms from
            # now on (Orin Nano, 1080 x 1920: a 4.2 GB volume)
            if not fits_free_memory(3 * 4 * image1.shape[0] * cells * cells, image1.device):
                self.release_graphs()
                _defer_volume(self.net)
                # the windows gathered in pixel blocks: the generic lookup copies its float16 neighbours to float32
                # (Orin, 1080 x 1920: 78 -> 35 s with the contiguous GMA operands of `_gma_attention_mlx`)
                override(self.net.memory_decoder, _windows, "encode_flow_token")
                self.deferred = True
        return super().__call__(image1, image2)

    def _forward_pair(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        # Keep the free-memory check and any change of volume implementation outside capture.
        return {"flow": _forward(self.net, image1, image2, fp16=self.fp16)}

    def module(self) -> torch.nn.Module:
        """Export the same full-resolution flow."""
        fp16 = self.fp16
        return Forward(self.net, lambda net, a, b: _forward(net, a, b, fp16=fp16))


def _gru_fp32_state(gru: _FusedGRU, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Compute convolution gates in fp16, and update recurrent state in float32.

    Both passes read one channels-last fp16 `[h | x]` buffer: `x` is cast into it once, then `h` and `r h` are
    written over its first channels (upstream concatenates and casts four times). `(1 - z) h + z q` as `lerp`.
    """
    b, hd, height, width = h.shape
    hx = torch.empty(
        (b, hd + x.shape[1], height, width), dtype=torch.float16, device=h.device, memory_format=torch.channels_last
    )
    hx[:, hd:] = x
    return _gru_hx(gru, h, hx)


def _unbiased(conv: torch.nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    """`conv(x)` before its bias: cuDNN adds a bias as a separate pass, which the next kernel takes over."""
    return conv._conv_forward(x, conv.weight, None)  # noqa: SLF001 - torch's own padding-mode handling


def _conv_relu(conv: torch.nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    """`relu(conv(x))` with the bias and the relu as one pass (`raft_flow.bias_res_relu_`, the same fp16 roundings)."""
    return raft_flow.bias_res_relu_(_unbiased(conv, x), conv.bias)


def _gru_hx(gru: _FusedGRU, h: torch.Tensor, hx: torch.Tensor) -> torch.Tensor:
    """`_gru_fp32_state` on its `[h | x]` buffer with `x` already in place (the first `h.shape[1]` channels free)."""
    hd = h.shape[1]
    hx[:, :hd] = h
    # fused gates, the convs' bias passes in them (older builds: below)
    if (z := flow_upsample.gru_state(_unbiased(gru.convzr1, hx), gru.convzr1.bias, h, hx)) is not None:
        h = flow_upsample.gru_blend(_unbiased(gru.convq1, hx), gru.convq1.bias, z, h, hx)
        z = flow_upsample.gru_state(_unbiased(gru.convzr2, hx), gru.convzr2.bias, h, hx)
        return flow_upsample.gru_blend(_unbiased(gru.convq2, hx), gru.convq2.bias, cast("torch.Tensor", z), h, None)
    for gate_name, candidate in (("convzr1", gru.convq1), ("convzr2", gru.convq2)):
        gate = cast("torch.nn.Conv2d", getattr(gru, gate_name))
        hx[:, :hd] = h
        z, r = gate(hx).float().sigmoid_().chunk(2, dim=1)
        torch.mul(r, h, out=hx[:, :hd])
        h = torch.lerp(h, candidate(hx).float().tanh_(), z)
    return h


def _update_block(  # noqa: PLR0913, PLR0917 - upstream GMAUpdateBlock.forward's arguments
    block: GMAUpdateBlock,
    net: torch.Tensor,
    inp: torch.Tensor,
    corr: torch.Tensor,
    flow: torch.Tensor,
    attention: tuple[torch.Tensor, ...],
    upsample: bool = True,  # noqa: FBT001, FBT002 - upstream's signature
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Upstream `GMAUpdateBlock.forward` with the GRU input `[inp | motion | global]` written into its fp16 buffer.

    Upstream concatenates the three float32 maps NCHW and the GRU casts them to its channels-last fp16 buffer, a
    transposing copy (Orin, 1080p: 17 ms per iteration). Here the motion features and so the aggregated ones are
    channels last (`_motion_encoder`), `inp` is cast once per forward, and each part is copied into its slice.
    """
    motion = block.encoder(flow, corr)
    glob = block.aggregator(attention, motion)
    cached = block.__dict__.get("_inp")
    if cached is None or cached[0] is not inp:
        cached = block.__dict__["_inp"] = (inp, _half_cl(inp))
    b, hd, height, width = net.shape
    parts = (cached[1], motion, glob)
    hx = torch.empty(
        (b, hd + sum(p.shape[1] for p in parts), height, width),
        dtype=torch.float16,
        device=net.device,
        memory_format=torch.channels_last,
    )
    c = hd
    for p in parts:
        hx[:, c : c + p.shape[1]] = p
        c += p.shape[1]
    net = _gru_hx(cast("_FusedGRU", block.gru), net, hx)
    delta_flow = block.flow_head(net)
    mask = 0.25 * block.mask(net) if upsample else None
    return net, mask, delta_flow


def _half_cl(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float16, memory_format=torch.channels_last)


def _motion_encoder(enc: BasicMotionEncoder, flow: torch.Tensor, corr: torch.Tensor) -> torch.Tensor:
    """Upstream `BasicMotionEncoder.forward` with fp16 channels-last convs; the features out in float32.

    `convf1` stays float32: the flow it reads reaches hundreds of pixels at 1080p, where float16 steps are 1/8 px.
    The features come out float32 channels last (`_update_block` copies them into the GRU buffer).
    """
    cor = _conv_relu(enc.convc2, _conv_relu(enc.convc1, _half_cl(corr)))
    flo = _conv_relu(enc.convf2, _half_cl(torch.relu_(enc.convf1(flow))))
    out = _conv_relu(enc.conv, torch.cat([cor, flo], dim=1))
    return torch.cat([out.float(), flow.contiguous(memory_format=torch.channels_last)], dim=1)  # channels last


def _upsample(_decoder: torch.nn.Module, flow: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return flow_upsample.convex(flow, mask)


class _Volume:
    """Upstream's all-pairs cost volume of one head, kept as its two feature maps: `f1` [B, N, C], `f2` [B, C, H, W].

    The volume (N x N float32, 4 GiB at 1080 x 1920) is never stored: the encoder makes its cost maps a chunk of query
    pixels at a time, and the decoder's windows are dot products with the sampled `f2` (bilinear sampling is linear).
    """

    def __init__(self, fmap1: torch.Tensor, fmap2: torch.Tensor) -> None:
        self.f1 = fmap1.flatten(2).transpose(1, 2)
        self.f2 = fmap2
        self.windows: tuple[torch.Tensor, torch.Tensor] | None = None  # the lookup's float16 copies, made once

    def window_features(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The two contiguous feature maps read by every correlation lookup."""
        if self.windows is None:
            b, c, h, w = self.f2.shape
            dtype = torch.float16 if self.f2.is_cuda else self.f2.dtype
            self.windows = (
                self.f1.to(dtype).contiguous(),
                self.f2.to(dtype).permute(0, 2, 3, 1).reshape(b, h * w, c).contiguous(),
            )
        return self.windows


def _corr(enc: MemoryEncoder, fmap1: torch.Tensor, fmap2: torch.Tensor) -> _Volume:
    """`MemoryEncoder.corr`, deferred (`_Volume`)."""
    assert enc.cfg.cost_heads_num == 1  # noqa: S101 - the released Small configuration
    if fmap1.is_cuda:
        # CUDA's cost encoder and its correlation lookup both use FP16 operands.
        fmap1, fmap2 = fmap1.half(), fmap2.half()
    return _Volume(fmap1, fmap2)


def _padded_cost_maps(f1: torch.Tensor, f2: torch.Tensor, h: int, w: int, rows: int) -> torch.Tensor:
    """Write the product into strided rows of the final cost map and clear the bottom fringe."""
    out = f1.new_empty((f1.shape[0], h + rows, w))
    torch.mm(f1, f2, out=out[:, :h, :].flatten(1))
    out[:, h:, :].zero_()
    return out[:, None]


def _encode(m: CostPerceiverEncoder, vol: _Volume, data: dict, context: torch.Tensor | None = None) -> torch.Tensor:
    """Upstream `CostPerceiverEncoder.forward`, the cost maps made and embedded per chunk of query pixels.

    Each chunk's maps (`f1` rows times `f2`), patch embedding and first latent projection run under float16 autocast
    (on CUDA); only the small latent tokens of the chunk are kept, in float32.
    """
    f1, f2 = vol.f1, vol.f2
    b, _, h, w = f2.shape
    n, k = h * w, m.cfg.cost_latent_token_num
    data["cost_maps"] = vol
    pe = m.patch_embed
    pad = (0, -w % pe.patch_size, 0, -h % pe.patch_size)
    # On Linux's native allocator the strided output avoids a padded copy and keeps the same process peak.
    direct_rows = (
        pad[1] == 0
        and pad[3] != 0
        and f1.is_cuda
        and sys.platform == "linux"
        and torch.cuda.get_allocator_backend() == "native"
    )
    s2d = pe.__dict__.get("_kernels") is not None and pe.__dict__["_kernels"].s2d is not None
    x, size = None, None
    for i in range(b):
        right_u = _s2d_columns(f2[i].flatten(1), h, w, h + pad[3], w + pad[1]) if s2d else None
        for s in range(0, n, pe.chunk):
            with torch.autocast(f2.device.type, torch.float16, enabled=f2.is_cuda):
                left, right = f1[i, s : s + pe.chunk], f2[i].flatten(1)
                if right_u is not None:
                    emb, size = _embed_s2d(pe, left, right_u, h + pad[3], w + pad[1])
                    emb = m.input_layer(m.latent_tokens, emb)
                    if x is None:
                        x = emb.new_empty((b * n, *emb.shape[1:]), dtype=torch.float32)
                    x[i * n + s : i * n + s + emb.shape[0]].copy_(emb)
                    del emb
                    continue
                if direct_rows:
                    maps = _padded_cost_maps(left, right, h, w, pad[3])
                else:
                    maps = F.pad(torch.matmul(left, right).view(-1, 1, h, w), pad)
                emb, size = pe._embed(maps, share_position=True)  # noqa: SLF001 - upstream's per-chunk embedding
                del maps
                emb = m.input_layer(m.latent_tokens, emb)
            if x is None:
                x = emb.new_empty((b * n, *emb.shape[1:]), dtype=torch.float32)
            x[i * n + s : i * n + s + emb.shape[0]].copy_(emb)
            del emb
    assert x is not None  # noqa: S101 - at least one pixel
    data["H3W3"] = size
    short_cut = x
    for idx, layer in enumerate(m.encoder_layers):
        x = layer(x)
        x = x.view(b, n, k, -1).permute(0, 2, 1, 3).reshape(b * k, n, -1)
        x = m.vertical_encoder_layers[idx](x, (h, w), context)
        x = x.view(b, k, n, -1).permute(0, 2, 1, 3).reshape(b * n, k, -1)
    return x + short_cut if m.cfg.cost_encoder_res is True else x


@dataclass
class _Embed:
    """What `_patch_embed` reads, made once by `_prepare_patch_embed`."""

    convs: tuple[torch.nn.Conv2d, torch.nn.Conv2d, torch.nn.Conv2d]  # `proj`, fp16 channels last
    ffn0: torch.Tensor  # `ffn_with_coord.0`, fp32 `[2 C, 2 C]`: columns `:C` the tokens', `C:` the position's
    ffn0_x: torch.Tensor  # its token half, fp16 `[C, 2 C]` (transposed)
    ffn0_bias: torch.Tensor  # fp32
    ffn2: tuple[torch.Tensor, torch.Tensor]  # `ffn_with_coord.2` as a linear, fp16
    norm: tuple[torch.Tensor, torch.Tensor]  # the LayerNorm's weight and bias, fp32 (`fastbb.ln_lastdim`)
    s2d: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None  # integrated GPUs: `_s2d_weights`
    position: dict[tuple[int, int], torch.Tensor] = field(default_factory=dict)  # `_patch_position`, per grid


def _patch_position(pe: PatchEmbed, e: _Embed, h: int, w: int, device: torch.device) -> torch.Tensor:
    """`ffn_with_coord.0`'s position half for an `h` x `w` patch grid: `W_pos pe + b`, `[h * w, 2 C]` float16."""
    if (h, w) not in e.position:
        from .net.FlowFormer.LatentCostFormer.attention import (  # noqa: PLC0415 - needs timm (libnet)
            ExpPositionEmbeddingSine,
            LinearPositionEmbeddingSine,
        )
        from .net.utils import coords_grid  # noqa: PLC0415 - next to the import above

        coord = coords_grid(1, h, w, device=device) * pe.patch_size + pe.patch_size / 2
        coord = coord.view(1, 2, -1).permute(0, 2, 1)
        enc = (LinearPositionEmbeddingSine if pe.pe == "linear" else ExpPositionEmbeddingSine)(coord, dim=pe.dim)[0]
        e.position[h, w] = torch.addmm(e.ffn0_bias, enc.float(), e.ffn0[:, pe.dim :].t()).half()
    return e.position[h, w]


# On SM120 the three 6 x 6 convolutions are faster with a smaller working set from 720p up.
# Keep the enclosing cost-volume chunk intact. Its latent attention changes rounding at smaller batches.
_PATCH_MAPS = 128  # fixed: measured chunk size (see above), not an architecture number
_PATCH_PIXELS = 14_400  # fixed: measured threshold, 720 x 1280 at stride 8
_PATCH_BATCH = 1024  # fixed: only complete batches, keeping the tail's convolution plans


def _blocked_embed(pe: PatchEmbed, x: torch.Tensor, *, share_position: bool = False) -> tuple[torch.Tensor, tuple]:
    """Group only the patch convolutions and MLP, reassembling the tokens before latent projection."""
    if x.shape[0] != _PATCH_BATCH or x.shape[-2] * x.shape[-1] < _PATCH_PIXELS:
        return _patch_embed(pe, x, share_position=share_position)
    parts = [_patch_embed(pe, maps, share_position=share_position) for maps in x.split(_PATCH_MAPS)]
    return torch.cat([tokens for tokens, _ in parts]), parts[0][1]


def _patch_embed(pe: PatchEmbed, x: torch.Tensor, *, share_position: bool = False) -> tuple[torch.Tensor, tuple]:
    """Upstream `PatchEmbed._embed` (`share_position`) on fp16 channels-last activations; tokens `[B, N, 2 C]` fp16.

    The convs run channels last (cuDNN converted every NCHW map to NHWC and back), the first two with their bias and
    ReLU fused (`cudnn_convolution_relu`: 1080p, 1024 maps, 12.4 -> 7.5 ms, the bias added in float32). The first 1 x 1
    conv of `ffn_with_coord` is split at its concatenation: its position half is the same for every map
    (`_patch_position`, the bias of a GEMM over the maps' tokens), and both 1 x 1 convs are GEMMs over the tokens,
    which channels last already are. The LayerNorm is `fastbb.ln_lastdim` on the fp16 tokens (fp32 statistics and
    weights; Orin, 1024 maps: 22.3 -> 4.1 ms against torch's fp16 LayerNorm; autocast ran it on an fp32 copy).
    """
    assert share_position  # noqa: S101 - the kernels encoder's only call
    e: _Embed = pe.__dict__["_kernels"]
    conv0, conv1, _ = e.convs
    if e.s2d is not None:
        y = _proj01_integrated(x, e.s2d, conv1)
    else:
        y = torch.cudnn_convolution_relu(
            x.half(), conv0.weight, conv0.bias, conv0.stride, cast("tuple[int, int]", conv0.padding), (1, 1), 1
        )
        y = torch.cudnn_convolution_relu(
            y, conv1.weight, conv1.bias, conv1.stride, cast("tuple[int, int]", conv1.padding), (1, 1), 1
        )
    return _embed_tail(pe, e, y)


def _embed_tail(pe: PatchEmbed, e: _Embed, y: torch.Tensor) -> tuple[torch.Tensor, tuple]:
    """`_patch_embed` after `proj`'s first two convs: the third conv, the coordinate MLP and the LayerNorm."""
    conv2 = e.convs[2]
    y = F.conv2d(y, conv2.weight, conv2.bias, conv2.stride, conv2.padding)
    b, c, h, w = y.shape
    tokens = y.permute(0, 2, 3, 1).reshape(b, h * w, c)  # a view: `y` is channels last
    position = _patch_position(pe, e, h, w, y.device)
    y = torch.baddbmm(position.expand(b, -1, -1), tokens, e.ffn0_x.expand(b, -1, -1)).relu_()
    y = F.linear(y, *e.ffn2)
    return fastbb.ln_lastdim(y.contiguous(), *e.norm, pe.norm.eps, bias_free=False), (h, w)


def _prepare_patch_embed(pe: PatchEmbed) -> None:
    """fp16 channels-last conv weights and the split `ffn_with_coord.0` for `_patch_embed`."""
    convs = tuple(m for m in pe.proj if isinstance(m, torch.nn.Conv2d))
    for m in convs:
        m.half().to(memory_format=torch.channels_last)
    ffn0, ffn2 = (cast("torch.nn.Conv2d", pe.ffn_with_coord[i]) for i in (0, 2))
    norm = pe.norm
    w0 = ffn0.weight.detach().float().flatten(1)
    conv0, conv1, conv2 = convs  # patch size 8
    assert ffn0.bias is not None and ffn2.bias is not None  # noqa: S101, PT018 - upstream's convs have biases
    pe.__dict__["_kernels"] = _Embed(
        convs=(conv0, conv1, conv2),
        ffn0=w0,
        ffn0_x=w0[:, : cast("int", pe.dim)].t().half().contiguous(),
        ffn0_bias=ffn0.bias.detach().float(),
        ffn2=(ffn2.weight.detach().flatten(1).half(), ffn2.bias.detach().half()),
        norm=(norm.weight.detach().float().contiguous(), norm.bias.detach().float().contiguous()),
        s2d=_s2d_weights(conv0, conv1) if _integrated(conv0.weight.device) else None,
    )
    blocked = (
        sys.platform == "linux"
        and conv0.weight.is_cuda
        and torch.cuda.get_device_capability(conv0.weight.device) == (12, 0)
    )
    override(pe, _blocked_embed if blocked else _patch_embed, "_embed")


def _integrated(device: torch.device) -> bool:
    """CUDA integrated GPUs (Jetson), where cuDNN's heuristics pick slow kernels for the 6 x 6 patch convs."""
    return device.type == "cuda" and torch.cuda.get_device_properties(device).is_integrated


def _s2d_weights(conv0: torch.nn.Conv2d, conv1: torch.nn.Conv2d) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`proj`'s first two convs (6 x 6, stride 2, padding 2) over space-to-depth inputs, channels last.

    conv1 as a 3 x 3 conv over the 2 x 2 space-to-depth of its padded input: tap `(2 i + a, 2 j + b)` of channel `c`
    goes to input channel `(2 a + b) C + c`, tap `(i, j)`. conv0 (1 channel, so its space-to-depth input is
    `pixel_unshuffle`'s) writes that input itself: output channel `(2 a + b) C0 + c` of a stride-2 4 x 4 conv is
    conv0's output pixel `(2 i + a, 2 j + b)`, its 3 x 3 space-to-depth taps at offset `(a, b)`. Returns the stride-2
    conv0 weight, its bias (fp16, repeated per offset) and conv1's weight.
    """
    out = []
    for conv in (conv0, conv1):
        assert (conv.stride, conv.kernel_size, conv.padding) == ((2, 2), (6, 6), (2, 2))  # noqa: S101 - patch 8
        w = conv.weight.detach()
        o, c = w.shape[:2]
        out.append(w.reshape(o, c, 3, 2, 3, 2).permute(0, 3, 5, 1, 2, 4).reshape(o, 4 * c, 3, 3))
    w0, w1 = out
    o0 = w0.shape[0]
    w4 = w0.new_zeros(4 * o0, w0.shape[1], 4, 4)
    for a in range(2):
        for b in range(2):
            w4[(2 * a + b) * o0 : (2 * a + b + 1) * o0, :, a : a + 3, b : b + 3] = w0
    assert conv0.bias is not None  # noqa: S101 - upstream's convs have biases
    return (
        w4.contiguous(memory_format=torch.channels_last),
        conv0.bias.detach().repeat(4),
        w1.contiguous(memory_format=torch.channels_last),
    )


def _proj01_integrated(
    x: torch.Tensor, s2d: tuple[torch.Tensor, torch.Tensor, torch.Tensor], conv1: torch.nn.Conv2d
) -> torch.Tensor:
    """`proj`'s first two convs + ReLU on integrated GPUs (Orin, 1080p, 1024 maps: all three convs 230 -> 73 ms).

    cuDNN runs the 6 x 6 stride-2 convs slowly (conv0, 1 channel: 133 ms; conv1: 44 ms NCHW, 65 ms channels last); as
    convs over space-to-depth inputs, channels last, they are fast (the same products, summed in another order).
    conv0 writes conv1's space-to-depth input directly (`_s2d_weights`), whose padding is one whole 2 x 2 cell: the
    border cells (and, at an odd side, the half cell past conv0's output) are zeroed after the conv. Orin, 1024 maps
    of 135 x 240: conv0 + the strided space-to-depth copy 14.6 + 33.3 -> 10.6 ms.
    """
    h, w = x.shape[-2:]
    xp = F.pad(x.half(), (2, 2 + w % 2, 2, 2 + h % 2))  # even sides for the unshuffle; the extra row / column unread
    return _proj01_s2d(F.pixel_unshuffle(xp, 2).contiguous(memory_format=torch.channels_last), h, w, s2d, conv1)


def _proj01_s2d(
    u: torch.Tensor, h: int, w: int, s2d: tuple[torch.Tensor, torch.Tensor, torch.Tensor], conv1: torch.nn.Conv2d
) -> torch.Tensor:
    """`_proj01_integrated` from `u`, the 2 x 2 space-to-depth (channels last) of the `h` x `w` maps padded by 2."""
    w4, b4, w1 = s2d
    h, w = (h - 2) // 2 + 1, (w - 2) // 2 + 1  # conv0's output
    hu, wu = (h + h % 2) // 2 + 2, (w + w % 2) // 2 + 2  # its padded space-to-depth grid
    y = torch.cudnn_convolution_relu(u, w4, b4, (2, 2), (2, 2), (1, 1), 1)
    y = y[:, :, :hu, :wu]  # the conv's output is a cell larger
    c0 = w4.shape[0] // 4
    y[:, :, 0].zero_()
    y[:, :, hu - 1].zero_()
    y[:, :, :, 0].zero_()
    y[:, :, :, wu - 1].zero_()
    if h % 2:  # the last cell row's second pixel row is padding
        y[:, 2 * c0 :, hu - 2].zero_()
    if w % 2:
        y[:, c0 : 2 * c0, :, wu - 2].zero_()
        y[:, 3 * c0 :, :, wu - 2].zero_()
    y = torch.cudnn_convolution_relu(y, w1, conv1.bias, (1, 1), (0, 0), (1, 1), 1)
    return y[:, :, : (h - 2) // 2 + 1, : (w - 2) // 2 + 1]


def _s2d_columns(right: torch.Tensor, h: int, w: int, hp: int, wp: int) -> torch.Tensor:
    """`right` `[C, h w]` (the target features of the cost maps) with its columns in `_proj01_s2d`'s `u` order.

    The maps `left @ right` padded to `hp` x `wp` (zeros) and then by 2 (plus 1 at an odd side), 2 x 2 space-to-depth,
    channels last: column `((i Wu + j) 4 + 2 a + b)` is map pixel `(2 i + a - 2, 2 j + b - 2)`, a zero column where
    that is padding. A GEMM with these columns writes `u` itself (no pad, unshuffle or layout copy of the maps).
    """
    hu, wu = (hp + 4 + hp % 2) // 2, (wp + 4 + wp % 2) // 2
    dev = right.device
    py = 2 * torch.arange(hu, device=dev)[:, None, None, None] + torch.arange(2, device=dev)[None, None, :, None] - 2
    px = 2 * torch.arange(wu, device=dev)[None, :, None, None] + torch.arange(2, device=dev)[None, None, None, :] - 2
    py, px = torch.broadcast_tensors(py, px)  # [hu, wu, 2, 2]
    valid = (py >= 0) & (py < h) & (px >= 0) & (px < w)
    index = torch.where(valid, py * w + px, h * w).flatten()
    return torch.cat((right, right.new_zeros(right.shape[0], 1)), dim=1).index_select(1, index)


def _embed_s2d(
    pe: PatchEmbed, left: torch.Tensor, right_u: torch.Tensor, hp: int, wp: int
) -> tuple[torch.Tensor, tuple]:
    """`_patch_embed` of the cost maps `left @ right` (padded to `hp` x `wp`), their space-to-depth made by the GEMM."""
    e: _Embed = pe.__dict__["_kernels"]
    assert e.s2d is not None  # noqa: S101 - integrated GPUs only
    hu, wu = (hp + 4 + hp % 2) // 2, (wp + 4 + wp % 2) // 2
    u = torch.mm(left.half(), right_u.half()).view(left.shape[0], hu, wu, 4).permute(0, 3, 1, 2)
    return _embed_tail(pe, e, _proj01_s2d(u, hp, wp, e.s2d, e.convs[1]))


def _broad_attention(att: BroadMultiHeadAttention, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Upstream `BroadMultiHeadAttention.forward`: the latent tokens `q` `[1, I, C]` attending to each map's patches.

    The scores of every head and token are one GEMM of the keys `[B J, C]` with the block-diagonal `[C, heads I]`
    matrix of the scaled per-head queries (the Small model's heads are 4 wide: the batched per-head einsum and SDPA,
    which pads them to 8, were slower). 1080p, float16 chunk of 1024 maps: 3.2 -> 1.9 ms. With `flow_upsample`'s
    `broad_attention` the scores, their softmax over the patches and the weighted sum are one pass per map, rounded
    as here (Orin, 1024 maps: 17.0 -> 4.8 ms).
    """
    heads, n, j = att.heads, k.shape[0], k.shape[1]
    tokens, d = q.shape[1], q.shape[-1] // heads
    if (heads, tokens, d) == (8, 4, 4) and q.dtype == torch.float16:  # the Small model: one pass (`flow_upsample`)
        qs = (q[0].view(tokens, heads, d).permute(1, 0, 2) * att.scale).float().reshape(heads * tokens, d)
        out = flow_upsample.broad_attention(qs.contiguous(), k.contiguous(), v.contiguous())
        if out is not None:  # older builds: the GEMM path below
            return out
    w = torch.block_diag(*(q[0].view(tokens, heads, d).permute(1, 2, 0) * att.scale))  # [heads d, heads I]
    scores = torch.matmul(k.reshape(n * j, -1), w).view(n, j, heads, tokens)
    out = torch.einsum("njhi,njhd->nihd", scores.softmax(1), v.view(n, j, heads, d))
    return out.reshape(n, tokens, heads * d)


def _token_attention(att: MultiHeadAttention, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Upstream `MultiHeadAttention.forward` for the decoder's single query per pixel (`q` `[N, 1, C]`).

    Each pixel's query meets only its own few cost tokens: the scores and the weighted sum are broadcast products
    reduced over the head width and the tokens, not `N * heads` 1-row bmms with their permuted copies (1080p, float32,
    8 tokens: 1.6 -> 0.7 ms per iteration).
    """
    n, j = k.shape[:2]
    heads = att.heads
    d = k.shape[-1] // heads
    scores = torch.mul(k.view(n, j, heads, d), q.view(n, 1, heads, d)).sum(-1).mul_(att.scale)  # [N, J, heads]
    weights = scores.softmax(1)
    return torch.mul(weights[..., None], v.view(n, j, heads, d)).sum(1).view(n, 1, heads * d)


def _windows(_decoder: MemoryDecoder, vol: _Volume, coords: torch.Tensor) -> torch.Tensor:
    """Upstream `encode_flow_token`: the (2 r + 1)^2 bilinear costs around each pixel's `coords` (zero outside).

    The 2 r + 2 integer neighbours' costs are gathered dot products of `f1` with `f2` (float16 on CUDA), then
    interpolated; the window index is x offset major, as upstream's grid.
    """
    b, c, h, w = vol.f2.shape
    f1, f2 = vol.window_features()
    side = 2 * RADIUS + 2
    xy = coords.float().flatten(2)
    out = torch.empty(b, h * w, (side - 1) ** 2, device=coords.device)
    steps = torch.arange(side, device=coords.device)
    for i in range(b):
        for s in range(0, h * w, LOOKUP_PIXELS):
            cx, cy = xy[i, 0, s : s + LOOKUP_PIXELS], xy[i, 1, s : s + LOOKUP_PIXELS]
            fx, fy = cx.floor(), cy.floor()
            wx, wy = (cx - fx)[:, None, None], (cy - fy)[:, None, None]
            gx, gy = fx.long()[:, None] - RADIUS + steps, fy.long()[:, None] - RADIUS + steps
            inside = ((gy >= 0) & (gy < h))[:, :, None] & ((gx >= 0) & (gx < w))[:, None, :]
            idx = gy.clamp(0, h - 1)[:, :, None] * w + gx.clamp(0, w - 1)[:, None, :]
            p = cx.shape[0]
            near = f2[i].index_select(0, idx.view(-1)).view(p, side * side, c)
            d = torch.bmm(near, f1[i, s : s + p, :, None]).view(p, side, side).float() * inside  # [pixel, y, x]
            v = (1 - wy) * ((1 - wx) * d[:, :-1, :-1] + wx * d[:, :-1, 1:]) + wy * (
                (1 - wx) * d[:, 1:, :-1] + wx * d[:, 1:, 1:]
            )
            out[i, s : s + p] = v.transpose(1, 2).reshape(p, -1)
    return out.view(b, h, w, -1).permute(0, 3, 1, 2)


def _windows_cuda(_decoder: MemoryDecoder, vol: _Volume, coords: torch.Tensor) -> torch.Tensor:
    """Build the local costs from the two feature maps without materializing a neighbourhood tensor."""
    b, _, h, w = vol.f2.shape
    f1, f2 = vol.window_features()
    xy = coords.float().permute(0, 2, 3, 1).contiguous()
    out = torch.empty((b, h, w, (2 * RADIUS + 1) ** 2), device=coords.device, dtype=torch.float32)
    cuda = raft_flow.load(coords.device)
    warps = 8  # each CUDA block computes eight complete windows
    for i in range(b):
        cuda.launch(
            "corr_lookup_flowformer",
            ((h * w + warps - 1) // warps, 1, 1),
            (warps * 32, 1, 1),
            f1[i],
            f2[i],
            h,
            w,
            xy[i],
            out[i],
        )
    return out.permute(0, 3, 1, 2)


def _gma_attention(att: Attention, fmap: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Upstream GMA `Attention.forward` (one head) in float16: the softmax matrix.

    Return the first rows up to `GMA_CUDA_MATRIX_BYTES` and the remaining queries and keys for fused attention.
    """
    assert att.heads == 1  # noqa: S101 - FlowFormer's GMA
    q, k = att.to_qk(fmap).chunk(2, dim=1)
    q = (att.scale * q).flatten(2).transpose(1, 2).half()
    k = k.flatten(2).transpose(1, 2).half()
    b, n = q.shape[:2]
    rows = min(n, GMA_CUDA_MATRIX_BYTES // (b * n * q.element_size()))
    matrix = softmax_rows_(torch.bmm(q[:, :rows], k.transpose(1, 2)))
    if rows == n:
        return (matrix,)
    return matrix, q[:, None, rows:].contiguous(), k[:, None].contiguous()


def _gma_aggregate(agg: Aggregate, attention: tuple[torch.Tensor, ...], fmap: torch.Tensor) -> torch.Tensor:
    """Upstream GMA `Aggregate.forward` with `_gma_attention`'s matrix rows and fused attention, in float16.

    `to_v` is an fp16 channels-last conv: its `[B, H W, C]` tokens are a view, and so is the result as an image.
    """
    b, _, h, w = fmap.shape
    v = agg.to_v(_half_cl(fmap)).flatten(2).transpose(1, 2)  # contiguous: channels last
    if len(attention) == 1:
        out = torch.bmm(attention[0], v)
    else:
        matrix, q, k = attention
        rows = matrix.shape[1]
        out = v.new_empty(v.shape)
        torch.bmm(matrix, v, out=out[:, :rows])
        out[:, rows:] = F.scaled_dot_product_attention(q, k, v[:, None], scale=1.0)[:, 0]
    out = out.view(b, h, w, -1).permute(0, 3, 1, 2)
    if agg.project is not None:
        out = agg.project(out.float())
    return torch.addcmul(fmap, agg.gamma, out)


def _encode_basic(m: BasicEncoder, x: torch.Tensor) -> torch.Tensor:
    """Channels-last FP16 feature extraction with CUDA instance normalization."""
    x = instance_norm(m.norm1, m.conv1(_half_cl(x)), RELU, inplace=True)
    return m.conv2(m.layer3(m.layer2(m.layer1(x))))


def _bounded_basic_forward(m: BasicEncoder, x: torch.Tensor) -> torch.Tensor:
    """Keep the batch of full-resolution features bounded; the following projection takes FP32."""
    if x.shape[0] > _ENCODER_BATCH and x.shape[-2] * x.shape[-1] >= _ENCODER_PIXELS:
        return torch.cat([_encode_basic(m, chunk).float() for chunk in x.split(_ENCODER_BATCH)])
    return _encode_basic(m, x).float()


def _prepare_basic(m: BasicEncoder) -> None:
    m.half().to(memory_format=torch.channels_last)
    for block in m.modules():
        if is_in_resblock(block):
            override(block, resblock_forward)
    override(m, _bounded_basic_forward)


class Kernels(Portable):
    """Fused convex upsampling, and no all-pairs volume or GMA matrix in float32.

    The cost volume is never stored (`_Volume`): its maps are made per chunk for the encoder, which embeds them in
    float16, and the decoder gathers its windows. GMA's attention runs in float16 (`_gma_attention`). 1080 x 1920: peak
    8699 -> 1800 MiB, 3937 -> 3145 ms.
    """

    module = Runner.module
    _GRAPH_PIXELS = 256 * 384  # fixed: larger pairs are GPU-bound

    def __init__(self, ctx: Context) -> None:
        """Run the motion encoder and GMA values in float16 and fuse the last prediction's upsampling."""
        super().__init__(ctx)
        self.deferred = True  # no volume: `_Volume`
        gru = self.net.get_submodule("memory_decoder.update_block.gru")
        for name in ("convzr1", "convq1", "convzr2", "convq2"):
            gru.get_submodule(name).half().to(memory_format=torch.channels_last)
        override(gru, _gru_fp32_state)
        block = self.net.memory_decoder.update_block
        from .net.FlowFormer.LatentCostFormer.gru import GMAUpdateBlock  # noqa: PLC0415 - as the imports below

        if isinstance(block, GMAUpdateBlock):
            override(block, _update_block)
        # The flow head stays float32: its updates accumulate over the iterations (1080p: mean 0.00072 -> 0.00062 px).
        block.encoder.half().to(memory_format=torch.channels_last)
        block.encoder.convf1.float()
        override(block.encoder, _motion_encoder)
        block.get_submodule("aggregator.to_v").half().to(memory_format=torch.channels_last)
        override(self.net.memory_decoder, _upsample, "upsample_flow")
        override(self.net.memory_encoder, _corr, "corr")
        from .net.FlowFormer.LatentCostFormer.cnn import BasicEncoder  # noqa: PLC0415 - needs timm

        for encoder in (self.net.memory_encoder.feat_encoder, self.net.context_encoder):
            if isinstance(encoder, BasicEncoder):
                _prepare_basic(encoder)
        override(self.net.memory_encoder.cost_perceiver_encoder, _encode)
        _prepare_patch_embed(self.net.memory_encoder.cost_perceiver_encoder.patch_embed)
        lookup = _windows_cuda if ctx.params.encoder_latent_dim == 256 else _windows  # noqa: PLR2004 - kernel width
        override(self.net.memory_decoder, lookup, "encode_flow_token")
        override(self.net.memory_decoder.att, _gma_attention)
        override(self.net.get_submodule("memory_decoder.update_block.aggregator"), _gma_aggregate)
        from .net.FlowFormer.LatentCostFormer.twins import GlobalSubSampleAttnRPE  # noqa: PLC0415 - needs timm

        override(self.net.memory_encoder.cost_perceiver_encoder.input_layer.multi_head_attn, _broad_attention)
        override(self.net.memory_decoder.decoder_layer.cross_attend.multi_head_attn, _token_attention)
        for m in self.net.modules():
            if isinstance(m, GlobalSubSampleAttnRPE):
                m.__dict__["_sdpa"] = True  # read by its forward
        self._graphs = SmallShapeGraphs(
            self._eager,
            pixels=self._GRAPH_PIXELS,
            enabled=ctx.params.cuda_graphs,
            capture_after=2,
            one_shape=True,
            capture_warmup=False,
        )

    def _eager(self, image1: torch.Tensor, image2: torch.Tensor) -> torch.Tensor:
        return _forward(self.net, image1, image2, fp16=self.fp16)

    def __call__(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        """Flow of a padded batch."""
        return {"flow": self._graphs(image1, image2)}

    def release_graphs(self) -> None:
        """Free the CUDA graph and its memory pool."""
        self._graphs.release()


MLX_EMBED_MAPS = 512  # fixed: cost maps embedded at a time in the MLX pass (float32 convs: 280 MB per map chunk)


def _encode_mlx(m: CostPerceiverEncoder, vol: _Volume, data: dict, context: torch.Tensor | None = None) -> torch.Tensor:
    """`_encode` for the MLX export: the cost maps made, embedded and projected per chunk, the latents concatenated.

    Upstream's patch embedding (`PatchEmbed._embed`) in the run dtype; no volume (4 GiB at 1080 x 1920) and none of the
    `[H W, patches, 2 C]` embeddings (8 GiB) is held whole.
    """
    pe = m.patch_embed
    # the embedding's dtype: on CUDA, `_corr` keeps the features in float16 (portable defers big volumes)
    dtype = next(pe.parameters()).dtype
    f1, f2 = vol.f1.to(dtype), vol.f2.to(dtype)
    b, _, h, w = f2.shape
    n, k = h * w, m.cfg.cost_latent_token_num
    data["cost_maps"] = vol
    pad = (0, -w % pe.patch_size, 0, -h % pe.patch_size)
    parts, size = [], None
    for i in range(b):
        for s in range(0, n, MLX_EMBED_MAPS):
            maps = F.pad(torch.matmul(f1[i, s : s + MLX_EMBED_MAPS], f2[i].flatten(1)).view(-1, 1, h, w), pad)
            emb, size = pe._embed(maps, share_position=True)  # noqa: SLF001 - upstream's per-chunk embedding
            parts.append(m.input_layer(m.latent_tokens, emb))
    data["H3W3"] = size
    x = short_cut = torch.cat(parts)
    for idx, layer in enumerate(m.encoder_layers):
        x = layer(x)
        x = x.view(b, n, k, -1).permute(0, 2, 1, 3).reshape(b * k, n, -1)
        x = m.vertical_encoder_layers[idx](x, (h, w), context)
        x = x.view(b, k, n, -1).permute(0, 2, 1, 3).reshape(b * n, k, -1)
    return x + short_cut if m.cfg.cost_encoder_res is True else x


def _windows_mlx(_decoder: MemoryDecoder, vol: _Volume, coords: torch.Tensor) -> torch.Tensor:
    """Upstream `encode_flow_token` as one `corr_windows` op (unscaled dot products, one level, radius 4)."""
    b, c, h, w = vol.f2.shape
    f1 = vol.f1.transpose(1, 2).reshape(b, c, h, w)
    return corr_windows(f1, [vol.f2], coords, RADIUS, 1.0)


def _gma_attention_mlx(att: Attention, fmap: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Upstream GMA `Attention.forward`, or for a matrix beyond `GMA_MATRIX_BYTES` (float32) `(q, k)`."""
    b, _, h, w = fmap.shape
    if b * att.heads * (h * w) ** 2 * 4 <= GMA_MATRIX_BYTES:
        return base_type(att).forward(att, fmap)
    q, k = att.to_qk(fmap).chunk(2, dim=1)
    q, k = (t.view(b, att.heads, -1, h * w).transpose(2, 3) for t in (q, k))
    if q.is_cuda:  # fused attention needs a contiguous head dimension, else the math backend writes the scores
        return (q * att.scale).contiguous(), k.contiguous()
    return q * att.scale, k


def _gma_aggregate_mlx(
    agg: Aggregate, attn: torch.Tensor | tuple[torch.Tensor, ...], fmap: torch.Tensor
) -> torch.Tensor:
    """Upstream GMA `Aggregate.forward`; with `(q, k)` fused attention (head size 128: no score matrix in MLX)."""
    if not isinstance(attn, tuple):
        return base_type(agg).forward(agg, attn, fmap)
    b, _, h, w = fmap.shape
    v = agg.to_v(fmap).view(b, agg.heads, -1, h * w).transpose(2, 3)
    v = v.contiguous() if v.is_cuda else v  # as `_gma_attention_mlx`'s `q` and `k`
    q, k = attn
    out = mps.attention(q, k, v, scale=1.0).transpose(2, 3).reshape(b, -1, h, w)  # MPS: in query blocks
    if agg.project is not None:
        out = agg.project(out)
    return fmap + agg.gamma * out


def _defer_volume(net: torch.nn.Module) -> None:
    """Swap the all-pairs volume and the GMA matrix of `net` for their memory-bound forms (MLX replay, MPS).

    As `Kernels`: the volume is deferred (`_Volume`), its maps made and embedded per chunk (`_encode_mlx`), the
    decoder's windows `corr_windows`, GMA's matrix recomputed by fused attention when it is large, and the cost
    encoder's sub-sampled attention fused.
    """
    encoder, decoder = cast("torch.nn.Module", net.memory_encoder), cast("torch.nn.Module", net.memory_decoder)
    override(encoder, _corr, "corr")
    override(cast("torch.nn.Module", encoder.cost_perceiver_encoder), _encode_mlx)
    override(decoder, _windows_mlx, "encode_flow_token")
    override(cast("torch.nn.Module", decoder.att), _gma_attention_mlx)
    override(net.get_submodule("memory_decoder.update_block.aggregator"), _gma_aggregate_mlx)
    from .net.FlowFormer.LatentCostFormer.twins import GlobalSubSampleAttnRPE  # noqa: PLC0415 - needs timm

    if next(net.parameters()).device.type == "mps":
        return  # MPS materialises a fused attention's scores too: upstream's grouped matrices there
    for m in net.modules():
        if isinstance(m, GlobalSubSampleAttnRPE):
            m.__dict__["_sdpa"] = True  # fused attention: 1080 x 1920 materialised 8 GB of float32 scores


class _Mlx(Portable):
    """The portable pass for the MLX replay without the all-pairs volume or a large GMA matrix (`_defer_volume`)."""

    def __init__(self, ctx: Context) -> None:
        """Load the network and swap the volume and the GMA matrix for their memory-bound forms."""
        super().__init__(ctx)
        if not self.deferred:
            _defer_volume(self.net)
            self.deferred = True


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(_Mlx)}
