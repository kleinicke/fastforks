"""MEMFOF runners: weights -> network and the forward pass of a pair."""

from __future__ import annotations

import copy
import functools
import math
import sys
from itertools import pairwise
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import check_fits
from fastforks._core.half import half_weights
from fastforks._core.patch import override
from fastforks._core.tracing import fixed_onnx_shape
from fastforks._core.volume_ops import corr_windows
from fastforks.flow._raft import ConvNextBlock, corr_lookup, fuse_convnext
from fastforks.flow._runner import Forward, Runner
from fastforks.kernels import cudnn_hacc, dpt_fused, raft_flow
from fastforks.kernels.flow_upsample import convex
from fastforks.shared import mlx_wrap
from fastforks.shared.bn_fold import fold_batchnorms
from fastforks.shared.cuda_graphs import TunablePairGraph

from .net.corr import CorrBlock
from .net.gma import Aggregate, Attention, rearrange
from .net.model import MEMFOF
from .net.resnet import BasicBlock
from .params import Params

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from fastforks._core.kernels import CubinModule
    from fastforks.flow._runner import Context

    from .net.update import GMAUpdateBlock

_REFINE_ROWS = 24  # fixed: rows per pointwise ConvNeXt chunk for large updates (memory bound, not numerics)
_REFINE_MIN_PIXELS = 16_384  # fixed: update size from which the pointwise work is chunked


def _net(ctx: Context) -> MEMFOF:
    net = MEMFOF()
    sd = ctx.state_dict()
    check_fits(net.state_dict(), sd, f"{ctx.variant.ref} checkpoint")
    net.load_state_dict(sd)
    return net.eval().to(ctx.device)


def _refine_in_rows(block: ConvNextBlock, image: torch.Tensor) -> torch.Tensor:
    """Keep the spatial convolutions whole and bound pointwise work for large CUDA updates."""
    if (
        torch.compiler.is_compiling()
        or torch.jit.is_tracing()
        or torch.is_grad_enabled()
        or image.shape[-2] * image.shape[-1] < _REFINE_MIN_PIXELS
    ):
        return ConvNextBlock.forward(block, image)
    features = block.dwconv(image).permute(0, 2, 3, 1)
    result = None
    layout = torch.channels_last if image.is_contiguous(memory_format=torch.channels_last) else torch.contiguous_format
    for start in range(0, features.shape[1], _REFINE_ROWS):
        part = features[:, start : start + _REFINE_ROWS]
        value = block.gamma * block.pwconv2(block.act(block.pwconv1(block.norm(part))))
        stop = start + value.shape[1]
        value = image[..., start:stop, :] + value.permute(0, 3, 1, 2)
        value = block.final(value.contiguous(memory_format=layout))
        if result is None:
            result = torch.empty(
                (value.shape[0], value.shape[1], features.shape[1], features.shape[2]),
                device=value.device,
                dtype=value.dtype,
                memory_format=layout,
            )
        result[..., start:stop, :] = value
        del part, value
    assert result is not None  # noqa: S101 - the nonempty feature map yields at least one group
    return result


class _Scaled(TunablePairGraph, Runner):
    """Upstream `scale_and_forward_flow`: the network sees the pair resized by `2^scale`, the flow is resized back."""

    def __init__(self, ctx: Context) -> None:
        """Check the card's `scale`."""
        super().__init__(ctx)
        if ctx.params.scale not in (0, 1):
            msg = f"{ctx.variant.ref}: card scale must be 0 or 1, not {ctx.params.scale!r}"
            raise ValueError(msg)

    def resize(self, x: torch.Tensor) -> torch.Tensor:
        """Double the pair (bilinear) when the card says `scale = 1`."""
        if self.ctx.params.scale == 0:
            return x
        return F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)

    def restore(self, flow: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:  # noqa: ARG002 - 2x then 0.5x: same size
        """Halve the flow field (bilinear) and its values when the card says `scale = 1`."""
        if self.ctx.params.scale == 0:
            return flow
        return F.interpolate(flow.float(), scale_factor=0.5, mode="bilinear", align_corners=False) * 0.5


_CORR_EXPORT_BYTES = 3 << 30  # first correlation level in one direction, float32


def _compact_lookup(
    levels: int, radius: int, first: torch.Tensor, second: torch.Tensor
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Two directions retain 11.1 GB of correlations at 1080p with 2x scaling. Round only their storage."""
    # Preserve the singleton head through matmul. Flattening it in the shared pyramid
    # costs an extra 4.8 GiB of TensorRT activation storage at 1080p.
    block = CorrBlock(first.float(), second.float(), levels, radius)
    pyramid = [x.half() for x in block.corr_pyramid]
    return lambda coords: corr_lookup(pyramid, coords, radius)


class Portable(_Scaled):
    """Plain PyTorch; on CUDA in fp16 the encoders and the update block run under autocast, the correlation in fp32.

    The ResNet BatchNorms are folded (`fold_bn`, as in kernels: a pre-folded float16 file serves both modes).
    """

    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.net = _net(ctx)
        fold_batchnorms(self.net)
        self.fp16 = ctx.dtype == "float16"
        if ctx.device.type == "mps":  # large GMA matrices are recomputed, not retained (small ones: upstream)
            override(self.net.att, _attention_qk)
            override(self.net.update_block.aggregator, _aggregate_sdpa)
        if ctx.device.type == "cuda" and self.fp16:
            for block in self.net.update_block.refine:
                override(block, _refine_in_rows)
            # channels-last weights: cuDNN's fp16 kernels skip the NCHW<->NHWC conversion around each conv
            # (375x1242 99.0 -> 84.0 ms, peak 695 -> 488 MB RTX 5060 Ti, Windows); float32 stays NCHW
            half_weights(self.net)  # reuse the autocast weights in the encoders and recurrent updates

    def _flow(self, image1: torch.Tensor, image2: torch.Tensor) -> torch.Tensor:
        pixels = image1.shape[-2] * image1.shape[-1] // 256  # of the 1/16 features
        # The public export calls this runner after scaling and padding. At 2x 1080p,
        # TensorRT 11.4 requests a 17.1 GB tactic with full-precision correlation storage.
        batch = image1.shape[0]
        if self.fp16 and fixed_onnx_shape(batch, *image1.shape[-2:]) and batch * pixels**2 * 4 >= _CORR_EXPORT_BYTES:
            lookup = functools.partial(_compact_lookup, self.net.corr_levels, self.net.corr_radius)
            return self.net.forward_pair(image1, image2, self.ctx.params.iters, corr_fn=lookup, fp16=True)
        if image1.device.type == "mps" and pixels**2 * 4 > _GMA_MATRIX_BYTES:
            # a float32 volume per direction would not fit unified memory (2160 x 3840: 4.2 GB each)
            corr_fn = functools.partial(_windows_in_chunks, self.net)
            return self.net.forward_pair(image1, image2, self.ctx.params.iters, corr_fn=corr_fn, fp16=self.fp16)
        return self.net.forward_pair(image1, image2, self.ctx.params.iters, fp16=self.fp16)

    def _forward_pair(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        """Flow of a padded batch."""
        return {"flow": self._flow(image1, image2)}

    def adjacent(self, frames: Iterable[torch.Tensor]) -> Iterator[torch.Tensor]:
        """Run the usual pair decoder, retaining one independent feature map for the following pair.

        The context encoder sees both images and must run again. The feature encoder sees each
        frame in isolation, under the pair's autocast settings. Keep its reader local to this clip.
        """
        local = copy.copy(self)
        local.net = copy.copy(self.net)
        pending: tuple[torch.Tensor, torch.Tensor] | None = None

        def encode(frame: torch.Tensor) -> torch.Tensor:
            nonlocal pending
            if pending is not None and pending[0] is frame:
                _, feature = pending
                pending = None
                return feature
            feature = self.net.fnet(frame)
            pending = frame, feature
            return feature

        # Shadow the child on the shallow copy. Its module registry and weights are shared.
        local.net.__dict__["fnet"] = encode
        for previous, current in pairwise(frames):
            yield local._forward_pair(previous, current)["flow"][0]  # noqa: SLF001 - bypass the copied graph cache

    def module(self) -> torch.nn.Module:
        """The network; returns the flow."""
        iters, fp16 = self.ctx.params.iters, self.fp16
        return Forward(self.net, lambda net, image1, image2: net.forward_pair(image1, image2, iters, fp16=fp16))


def _kernel_lookup(k: CubinModule, f1: torch.Tensor, f2: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
    """The 4-level 9 x 9 windows of the correlation computed on the fly by `raft_flow`: O(HW) memory, no volume.

    Upstream's pyramid halves fmap2 bilinearly (align_corners=False, scale 0.5), which is 2 x 2 average pooling, and
    pooling commutes with the dot product, so only the pooled fmap2 pyramid is kept (fp16). Operands are the fp16
    features with fp32 sums and bilinear weights; the windows are written in fp16, which the update block casts them to.
    """
    b, c, h, w = f1.shape
    a = f1.to(torch.float16).permute(0, 2, 3, 1).contiguous()
    pyr = [x.permute(0, 2, 3, 1) for x in raft_flow.feature_pyramid(f2, 4)]
    side = 4 * 81
    scale = 1 / math.sqrt(c)

    def lookup(coords: torch.Tensor) -> torch.Tensor:
        xy = coords.permute(0, 2, 3, 1).contiguous()
        out = torch.empty(b, h, w, side, dtype=torch.float16, device=coords.device)
        for i in range(b):
            raft_flow.corr_lookup(k, "corr_tile_c1024_r4", a[i], [p[i] for p in pyr], h, w, xy[i], out[i], side, scale)
        return out.permute(0, 3, 1, 2)

    return lookup


_GMA_PIXELS = 32_400  # fixed: measured threshold, 1080 x 1920 with 2x scaling and stride 16
_GMA_ROWS = 4096  # fixed: up to 60 MiB of half partial products per tile
_GMA_PARTS = 15  # fixed: 2160 keys per partial sum


def _aggregate_split(agg: Aggregate, attn: torch.Tensor, fmap: torch.Tensor) -> torch.Tensor:
    """Split the long attention reduction into batched products with a float32 final sum."""
    b, _, h, w = fmap.shape
    n = h * w
    if b != 1 or agg.heads != 1 or n != _GMA_PIXELS or attn.dtype != torch.float16 or not attn.is_contiguous():
        return Aggregate.forward(agg, attn, fmap)
    values = agg.to_v(fmap).flatten(2).transpose(1, 2)
    # Slice the keys by stride. Making these views contiguous would copy 2 GiB at every update.
    scores = attn.view(n, _GMA_PARTS, -1).transpose(0, 1)
    channels = values.shape[-1]
    result = values.new_empty(n, channels)
    blocks = values.view(_GMA_PARTS, -1, channels)
    for rows, dest in zip(scores.split(_GMA_ROWS, 1), result.split(_GMA_ROWS), strict=True):
        dest.copy_(torch.bmm(rows, blocks).sum(0, dtype=torch.float32))
    out = result.t().view(1, channels, h, w)
    if agg.project is not None:
        out = agg.project(out)
    return fmap + agg.gamma * out


def _refine_motion(
    block: GMAUpdateBlock,
    net: torch.Tensor,
    inp: torch.Tensor,
    motion_features: torch.Tensor,
    attention: torch.Tensor,
) -> torch.Tensor:
    """Pack the fixed channels once per motion update. Only the hidden state changes between blocks."""
    # The four flow channels in motion_features are still float32. Preserve them in the attention residual
    # before doing the same cast as `fuse_convnext`, directly into the channels-last input of both blocks.
    global_motion = block.aggregator(attention, motion_features)
    batch, channels, height, width = net.shape
    packed = torch.empty(
        (batch, 4 * channels, height, width), device=net.device, dtype=torch.float16, memory_format=torch.channels_last
    )
    hidden, context, local, aggregated = packed.chunk(4, dim=1)
    context.copy_(inp)
    local.copy_(motion_features)
    aggregated.copy_(global_motion)
    del global_motion
    for layer in block.refine:
        hidden.copy_(net)
        net = layer(packed)
    return net


def _fuse_refinement(update: GMAUpdateBlock, gemms: dpt_fused.DptFused) -> None:
    blocks = cast("list[ConvNextBlock]", list(update.refine))
    if all(fuse_convnext(block, gemms) for block in blocks):  # equal widths: all or none
        override(update, _refine_motion, "refine_motion")


class Kernels(Portable):
    """The portable fp16 pass with the correlation windows computed on the fly (`raft_flow`): no all-pairs volume."""

    def __init__(self, ctx: Context) -> None:
        """Build the network and bind the lookup kernel."""
        super().__init__(ctx)
        _fuse_refinement(self.net.update_block, dpt_fused.load(ctx.device))
        for encoder in (self.net.cnet, self.net.fnet):
            cudnn_hacc.join_act(encoder.resnet)
        for m in self.net.modules():
            if isinstance(m, BasicBlock):
                override(m, cudnn_hacc.resnet_block)
        if sys.platform == "linux" and torch.cuda.get_device_capability(ctx.device) == (12, 0):
            override(self.net.update_block.aggregator, _aggregate_split)
        self.lookup = functools.partial(_kernel_lookup, raft_flow.load(ctx.device))
        head = self.net.upsample_weight[-1]
        # Only the second 9 x 16² logits produce the forward flow returned by this task.
        forward_channels = 9 * 16**2
        if not isinstance(head, torch.nn.Conv2d) or head.bias is None or head.out_channels != 2 * forward_channels:
            msg = "Unexpected MEMFOF upsampling head"
            raise ValueError(msg)
        head.out_channels = forward_channels
        head.weight = torch.nn.Parameter(head.weight[forward_channels:].detach().clone(), requires_grad=False)
        head.bias = torch.nn.Parameter(head.bias[forward_channels:].detach().clone(), requires_grad=False)
        cudnn_hacc.load(ctx.device)
        cudnn_hacc.route_convs(self.net.modules(), exact=True)

    def _forward_pair(self, image1: torch.Tensor, image2: torch.Tensor) -> dict[str, torch.Tensor]:
        """Flow of a padded batch."""
        iters = self.ctx.params.iters
        return {
            "flow": self.net.forward_pair(image1, image2, iters, corr_fn=self.lookup, fp16=True, upsample_flow=convex)
        }

    def module(self) -> torch.nn.Module:
        """No exportable module: the lookup is a kernel launch."""
        return Runner.module(self)


_GMA_MATRIX_BYTES = 1 << 30  # fixed: float32 attention matrix from which MLX and MPS recompute it (memory bound)
_QUERY_ROWS = 4096  # fixed: queries per attention call on Apple MPS (memory bound, not numerics)
_WINDOW_PIXELS = 2048  # fixed: pixels per correlation lookup chunk on Apple MPS (memory bound, not numerics)


def _windows(net: MEMFOF, f1: torch.Tensor, f2: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
    """`CorrBlock`'s windows without its all-pairs volumes: the pooled f2 pyramid and `corr_windows` (one kernel).

    Upstream halves f2 bilinearly (align_corners=False, scale 0.5), which is 2 x 2 average pooling, and pooling commutes
    with the dot product. At `scale = 1` (2160 x 3840 frames) each direction's volume alone is 4.2 GB in float32.
    """
    levels = [f2]
    for _ in range(net.corr_levels - 1):
        levels.append(F.avg_pool2d(levels[-1], 2))
    radius, scale = net.corr_radius, f1.shape[1] ** -0.5
    return lambda coords: corr_windows(f1, levels, coords, radius, scale)


def _windows_in_chunks(net: MEMFOF, f1: torch.Tensor, f2: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
    """`_windows` `_WINDOW_PIXELS` pixels at a time: the eager gather holds (2r + 2)^2 features per pixel."""
    levels = [f2]
    for _ in range(net.corr_levels - 1):
        levels.append(F.avg_pool2d(levels[-1], 2))
    radius, scale = net.corr_radius, f1.shape[1] ** -0.5
    h, w = f1.shape[-2:]
    rows = f1.flatten(2).unsqueeze(2)

    def lookup(coords: torch.Tensor) -> torch.Tensor:
        xy = coords.flatten(2).unsqueeze(2)
        parts = [
            corr_windows(a, levels, c, radius, scale)
            for a, c in zip(rows.split(_WINDOW_PIXELS, -1), xy.split(_WINDOW_PIXELS, -1), strict=True)
        ]
        return torch.cat(parts, -1).view(f1.shape[0], -1, h, w)

    return lookup


def _attention_qk(att: Attention, fmap: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Upstream's attention matrix, or (scaled queries, keys) when it is large: `_aggregate_sdpa` recomputes it."""
    b, _, h, w = fmap.shape
    if b * att.heads * (h * w) ** 2 * 4 <= _GMA_MATRIX_BYTES:
        return Attention.forward(att, fmap)
    q, k = att.to_qk(fmap).chunk(2, dim=1)
    q, k = (rearrange(t, "b (h d) x y -> b h (x y) d", h=att.heads) for t in (q, k))
    return q * (att.scale * math.log(h * w, 3)), k


def _aggregate_sdpa(
    agg: Aggregate, attn: torch.Tensor | tuple[torch.Tensor, torch.Tensor], fmap: torch.Tensor
) -> torch.Tensor:
    """Upstream's aggregation; with (queries, keys) one attention op (MLX runs it in query blocks: no N^2 matrix)."""
    if not isinstance(attn, tuple):
        return Aggregate.forward(agg, attn, fmap)
    _, _, h, w = fmap.shape
    v = rearrange(agg.to_v(fmap), "b (h d) x y -> b h (x y) d", h=agg.heads)
    q, k = attn
    v = v.to(q.dtype)
    if q.device.type == "mps":  # one call materialises the whole N x N matrix there: query rows in chunks
        out = torch.cat([F.scaled_dot_product_attention(part, k, v, scale=1.0) for part in q.split(_QUERY_ROWS, 2)], 2)
    else:
        out = F.scaled_dot_product_attention(q, k, v, scale=1.0)
    out = rearrange(out, "b h (x y) d -> b (h d) x y", x=h, y=w)
    if agg.project is not None:
        out = agg.project(out)
    return fmap + agg.gamma * out


class _Mlx(Portable):
    """The portable pass for the MLX replay: correlation windows without volumes, the large GMA matrix recomputed."""

    def __init__(self, ctx: Context) -> None:
        """Build the network and swap the volume and the attention matrix for their memory-bound forms."""
        super().__init__(ctx)
        override(self.net.att, _attention_qk)
        override(self.net.update_block.aggregator, _aggregate_sdpa)

    def _flow(self, image1: torch.Tensor, image2: torch.Tensor) -> torch.Tensor:
        corr_fn = functools.partial(_windows, self.net)
        return self.net.forward_pair(image1, image2, self.ctx.params.iters, corr_fn=corr_fn, fp16=self.fp16)


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(_Mlx, attrs=(), methods=("_flow",), half_wino_f32=True)}
