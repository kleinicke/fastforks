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
from fastforks._core.half import fp16_accumulate, half_weights
from fastforks._core.patch import override
from fastforks._core.tracing import fixed_onnx_shape
from fastforks._core.volume_ops import corr_windows
from fastforks.flow._raft import corr_lookup
from fastforks.flow._runner import Forward, Runner
from fastforks.kernels import cudnn_hacc, dpt_fused, fs, raft_flow
from fastforks.kernels.flow_upsample import convex
from fastforks.shared import mlx_wrap, precise_conv
from fastforks.shared.bn_fold import fold_bn
from fastforks.shared.cuda_graphs import TunablePairGraph

from .net.corr import CorrBlock
from .net.gma import Aggregate, Attention, rearrange
from .net.layer import ConvNextBlock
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
        value = block.pwconv2(block.act(block.pwconv1(block.norm(part))))
        if block.gamma is not None:
            value = block.gamma * value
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


_FUSED: list = []
_FS: list = []


def _dwconv(dw: torch.nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    """Depthwise 7 x 7 conv + bias of a channels-last fp16 map with the tiled `fs` kernel (cuDNN: ~1 ms a call)."""
    b, c, h, w = x.shape
    if dw.kernel_size != (7, 7) or b != 1 or c % 8 or not _FS:
        return dw(x)
    if not hasattr(dw, "_wt"):
        dw._wt = dw.weight.detach().float().view(-1, 49).t().contiguous()  # noqa: SLF001 - [(ky, kx), C]
        dw._bf = dw.bias.detach().float().contiguous()  # noqa: SLF001
    wt, bf = dw._wt, dw._bf  # noqa: SLF001
    out = torch.empty_like(x)
    _FS[0].launch("dwconv7_nhwc", ((w + 31) // 32, (h + 15) // 16, c // 8), (8, 16, 1), x, wt, bf, out, h, w, c)
    return out


def _refine_fused(block: ConvNextBlock, image: torch.Tensor) -> torch.Tensor:
    """`ConvNextBlock.forward` in fp16 end to end: LayerNorm, GELU MLP, layer scale and residual in GEMM epilogues.

    Autocast runs the LayerNorm in fp32 and casts its output, the MLP input and the residual sum back (about 16 ms of
    copies in the 1080 x 1920 forward); here the tensors stay fp16 and the 2048-wide hidden layer is one GEMM + GELU.
    """
    f = _FUSED[0]
    ln_w, ln_b, gamma = block.__dict__["_fused"]
    x = image if image.dtype == torch.float16 else image.half()
    x = x.contiguous(memory_format=torch.channels_last)
    b, c, h, w = x.shape
    with torch.autocast("cuda", enabled=False):
        y = F.layer_norm(_dwconv(block.dwconv, x).permute(0, 2, 3, 1), (c,), ln_w, ln_b, block.norm.eps)
        hid = f.gemm(y.reshape(-1, c), block.pwconv1.weight, block.pwconv1.bias, act=f.gelu)
        res = x.permute(0, 2, 3, 1).reshape(-1, c)
        out = f.gemm(hid, block.pwconv2.weight, block.pwconv2.bias, scale=gamma, res=res)
        return block.final(out.view(b, h, w, c).permute(0, 3, 1, 2))


def _hacc_block_conv(
    conv: torch.nn.Conv2d, x: torch.Tensor, res: torch.Tensor | None, *, relu: bool = True
) -> torch.Tensor:
    """The fp16-accumulate conv with the bias the cuDNN plan did not fuse, the residual and the ReLU in one kernel."""

    def epilogue(y: torch.Tensor, bias: torch.Tensor | None) -> None:
        raft_flow.bias_res_relu_(y, bias, res, relu=relu)

    x = x if x.dtype == torch.float16 else x.half()
    return cudnn_hacc.conv_half_acc(
        x,
        conv.weight,
        conv.bias,
        cast("tuple[int, int]", conv.padding),
        conv.stride,
        conv.dilation,
        fuse_bias=True,
        epilogue=epilogue,
    )


def _conv_bias_act(conv: torch.nn.Conv2d, x: torch.Tensor, res: torch.Tensor | None = None) -> torch.Tensor:
    """`relu(conv(x) + bias [+ res])`: the conv without its bias, then the rest in one kernel (same fp16 roundings).

    When the card lists `pad_conv` (marked per conv at build): one fp32-accumulating fused conv with the bias, residual
    and ReLU on the fp32 sum (one rounding instead of two).
    """
    if getattr(conv, "_precise", False):
        return precise_conv.conv(x, conv.weight, conv.bias, res, conv.padding, conv.stride, 1)  # ty: ignore[invalid-argument-type]
    out = F.conv2d(x, conv.weight, None, conv.stride, conv.padding, conv.dilation, conv.groups)
    return raft_flow.bias_res_relu_(out, conv.bias, res)


def _plain(block: BasicBlock, x: torch.Tensor) -> bool:
    """Whether the block's convolutions can run as cuDNN's fused conv + bias + ReLU (fp16 channels-last, no hacc)."""
    return (
        x.dtype == torch.float16
        and x.is_contiguous(memory_format=torch.channels_last)
        and not getattr(block.conv1, "_hacc", False)
        and not getattr(block.conv2, "_hacc", False)
        and block.conv1.weight.dtype == torch.float16
        and block.conv1.bias is not None
        and block.conv2.bias is not None
    )


def _basic_block(block: BasicBlock, x: torch.Tensor) -> torch.Tensor:
    """ResNet block with the unfused conv bias, the residual add and the ReLUs fused (BatchNorms folded)."""
    identity = x if block.downsample is None else block.downsample(x)
    if _plain(block, x):
        return _conv_bias_act(block.conv2, _conv_bias_act(block.conv1, x), identity)
    if getattr(block.conv1, "_hacc", False):
        out = _hacc_block_conv(block.conv1, x, None)
    else:
        out = block.relu(block.bn1(block.conv1(x)))
    if getattr(block.conv2, "_hacc", False) and identity.dtype == torch.float16:
        return _hacc_block_conv(block.conv2, out, identity)
    return raft_flow.bias_res_relu_(block.bn2(block.conv2(out)), None, identity)


# Cards listing `pad_conv` (local only, none yet) run the fp32-accumulate block convs on its fused conv
# (`shared.precise_conv`) instead of a cuDNN conv + the `bias_res_relu_` pass (results/kgap_trt/memfof_precise).

# 3 x 3 convolutions run with fp16 accumulation: the head convolutions and the first two feature-encoder stages. Each
# further one (fnet stage 3, the context encoder, the update block) pushes memfof-spring over its golden tolerance
# (mean flow diff 1.1e-3 px vs 9.9e-4).
_HACC_PREFIX = ("init_conv", "upsample_weight.0", "flow_head.0", "fnet.resnet.layer1", "fnet.resnet.layer2")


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
        _fold_batchnorms(self.net)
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
    x = f2.to(torch.float16).contiguous(memory_format=torch.channels_last)
    pyr = [x.permute(0, 2, 3, 1)]
    for _ in range(3):
        x = F.avg_pool2d(x, 2)
        pyr.append(x.permute(0, 2, 3, 1))
    side = 4 * 81
    scale = 1 / math.sqrt(c)

    def lookup(coords: torch.Tensor) -> torch.Tensor:
        xy = coords.permute(0, 2, 3, 1).contiguous()
        out = torch.empty(b, h, w, side, dtype=torch.float16, device=coords.device)
        for i in range(b):
            raft_flow.corr_lookup(k, "corr_tile_c1024_r4", a[i], [p[i] for p in pyr], h, w, xy[i], out[i], side, scale)
        return out.permute(0, 3, 1, 2)

    return lookup


def _fold_batchnorms(net: torch.nn.Module) -> None:
    """Fold each ResNet BatchNorm into the convolution before it; the `bn` becomes an identity."""
    for mod in list(net.modules()):
        if isinstance(mod, torch.nn.Sequential):
            for i in range(len(mod) - 1):
                if isinstance(mod[i], torch.nn.Conv2d) and isinstance(mod[i + 1], torch.nn.BatchNorm2d):
                    fold_bn(mod[i], mod[i + 1])
                    mod[i + 1] = torch.nn.Identity()
        for name, child in list(mod.named_children()):
            conv = getattr(mod, "conv" + name[2:], None) if name.startswith("bn") else None
            if isinstance(child, torch.nn.BatchNorm2d) and isinstance(conv, torch.nn.Conv2d):
                fold_bn(conv, child)
                setattr(mod, name, torch.nn.Identity())


_GMA_PIXELS = 32_400  # 1080 x 1920 with 2x scaling and stride 16
_GMA_ROWS = 4096  # up to 60 MiB of half partial products per tile
_GMA_PARTS = 15  # 2160 keys per partial sum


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
    with fp16_accumulate():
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
    # before doing the same cast as _refine_fused, directly into the channels-last input of both blocks.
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


def _fuse_refinement(update: GMAUpdateBlock) -> None:
    for block in cast("Iterable[ConvNextBlock]", update.refine):
        if block.gamma is not None and block.pwconv1.in_features % 8 == 0 and block.pwconv1.out_features % 8 == 0:
            block.__dict__["_fused"] = (
                block.norm.weight.detach().half(),
                block.norm.bias.detach().half(),
                block.gamma.detach().float().contiguous(),
            )
            override(block, _refine_fused)
    if all("_fused" in block.__dict__ for block in update.refine):
        override(update, _refine_motion, "refine_motion")


class Kernels(Portable):
    """The portable fp16 pass with the correlation windows computed on the fly (`raft_flow`): no all-pairs volume."""

    def __init__(self, ctx: Context) -> None:
        """Build the network and bind the lookup kernel."""
        super().__init__(ctx)
        _FUSED[:] = [dpt_fused.load(ctx.device)]
        _FS[:] = [fs.load(ctx.device)]
        cudnn_hacc.load(ctx.device)
        for name, m in self.net.named_modules():
            if isinstance(m, torch.nn.Conv2d) and m.kernel_size == (3, 3) and name.startswith(_HACC_PREFIX):
                override(m, cudnn_hacc.module_conv_fused_bias)
                m._hacc = True  # noqa: SLF001 - read by `_basic_block`
        _fuse_refinement(self.net.update_block)
        precise = "pad_conv" in ctx.card.kernel_libs_on(ctx.device) and precise_conv.available(ctx.device)
        for m in self.net.modules():
            if isinstance(m, BasicBlock):
                override(m, _basic_block)
                for conv in (m.conv1, m.conv2):
                    conv.__dict__["_precise"] = precise and conv.dilation == (1, 1) and conv.groups == 1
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
