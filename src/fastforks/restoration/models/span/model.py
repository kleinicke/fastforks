"""SPAN runners: the network of hongyuanyu/SPAN and BasicSR's test call (`net(lq)`, clamped to `[0, 1]`).

Upstream's `Conv3XC` re-fuses its training branches (1 x 1 -> 3 x 3 -> 1 x 1 + 1 x 1 skip) into `eval_conv` on every
eval forward; here they are fused once at load (`update_params`, upstream's own code) and the forward is the fused 3 x 3
conv (+ leaky ReLU where upstream has one). The input mean is a plain attribute upstream (`type_as` per call), here a
buffer of the network's dtype and device.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import load_strict
from fastforks._core.errors import WeightsError
from fastforks._core.half import fp16_accumulate
from fastforks._core.patch import is_base, override
from fastforks.kernels import cudnn_hacc, sr_conv, sr_ops
from fastforks.restoration._runner import Forward, Runner
from fastforks.shared import mlx_wrap

from .net import SPAN
from .net.span_arch import SPAB, Conv3XC
from .params import Params

if TYPE_CHECKING:
    from collections.abc import Mapping

    from fastforks.restoration._runner import Context


def _fused(m: Conv3XC, x: torch.Tensor) -> torch.Tensor:
    """`Conv3XC.forward` in eval mode, without re-fusing the weights."""
    out = m.eval_conv(x)
    return F.leaky_relu(out, negative_slope=0.05) if m.has_relu else out


def _skeleton(p: Params) -> SPAN:
    """The network of `p` without its checkpoint (built on the CPU: upstream makes its mean with `torch.Tensor`)."""
    with torch.device("cpu"):
        return SPAN(3, 3, feature_channels=p.channels, upscale=p.scale)


def _network(ctx: Context) -> SPAN:
    """The upstream network with the checkpoint, every `Conv3XC`'s branches fused into `eval_conv` (float32, CPU)."""
    net = _skeleton(ctx.params)
    load_strict(net, ctx.state_dict(key="params_ema"), f"{ctx.variant.ref} checkpoint")
    for m in net.modules():
        if isinstance(m, Conv3XC):
            m.update_params()
    return net.eval()


class Portable(Runner):
    """Plain PyTorch in the card's dtype."""

    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network and fuse its `Conv3XC` branches once."""
        super().__init__(ctx)
        self.net = _network(ctx)
        for m in self.net.modules():
            if isinstance(m, Conv3XC):
                del m.sk, m.conv  # training branches, folded into eval_conv
                override(m, _fused)
        mean = self.net.mean
        del self.net.mean
        self.net.register_buffer("mean", mean, persistent=False)
        self.net.eval().to(ctx.device, getattr(torch, ctx.dtype))
        if ctx.device.type == "cuda" and ctx.dtype == "float16":
            # channels-last weights: cuDNN's fp16 kernels skip the NCHW<->NHWC conversion around each conv
            # (512x512 x2 23.6 -> 17.2 ms, peak 606 -> 498 MB, RTX 5060 Ti, Windows); float32 stays NCHW
            self.net.to(memory_format=torch.channels_last)

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """The upscaled batch."""
        return {"image": self.net(image.to(getattr(torch, self.ctx.dtype)))}

    def module(self) -> torch.nn.Module:
        """The network in the card's dtype."""
        dtype = getattr(torch, self.ctx.dtype)
        return Forward(self.net, lambda net, image: net(image.to(dtype)))


def _hacc_conv(conv: torch.nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    return cudnn_hacc.conv_half_acc(x, conv.weight, conv.bias, conv.padding, conv.stride, conv.dilation)  # ty: ignore[invalid-argument-type]


def _span_block(m: SPAB, x: torch.Tensor, *, keep_tap: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
    first = m.act1(m.c1_r(x))
    second = m.act1(m.c2_r(first))
    tap = first if keep_tap else None
    del first
    return sr_ops.residual(m.c3_r(second), x, attention=True), tap


def _span(m: SPAN, x: torch.Tensor) -> torch.Tensor:
    """Consume the six block outputs as they run; only the first output and the final block's tap feed conv_cat."""
    base = m.conv_1((x - m.mean) * m.img_range)
    first, _ = _span_block(m.block_1, base)
    y = first
    for block in (m.block_2, m.block_3, m.block_4, m.block_5):
        y, _ = _span_block(block, y)
    y, tap = _span_block(m.block_6, y, keep_tap=True)
    assert tap is not None  # noqa: S101 - keep_tap=True returns the intermediate activation
    return m.upsampler(m.conv_cat(torch.cat((base, m.conv_2(y), first, tap), 1)))


def _conv_args(m: Conv3XC) -> tuple[torch.Tensor, torch.Tensor]:
    conv = m.eval_conv
    return conv.weight, conv.get_parameter("bias")


def _span_features(m: SPAN, x: torch.Tensor, cat: torch.Tensor) -> None:
    """conv_cat's four inputs written straight into their slices of `cat`."""
    lib = sr_conv.load(x.device)
    c = cat.shape[1] // 4
    base, mid, first, tap = (cat[:, i * c : (i + 1) * c] for i in range(4))

    def into_base(y: torch.Tensor, bias: torch.Tensor | None) -> None:  # the bias add stores into the slice
        if bias is None:
            base.copy_(y)
        else:
            torch.add(y, bias.view(1, -1, 1, 1), out=base)

    # 3 input channels: cuDNN (sr_conv on 8 zero-padded channels: +2.5 % error vs float32, span/RESULTS.md)
    cudnn_hacc.conv_half_acc((x - m.mean) * m.img_range, *_conv_args(m.conv_1), (1, 1), (1, 1), epilogue=into_base)
    # dense scratch (tap / mid slices as scratch: -30 % peak, +6 % time); the gate in place from block 3 on
    t1, t2, ya = (torch.empty_like(base, memory_format=torch.channels_last) for _ in range(3))
    y = base
    for i, (block, out) in enumerate(
        ((m.block_1, first), *((b, ya) for b in (m.block_2, m.block_3, m.block_4, m.block_5, m.block_6)))
    ):
        a = tap if i == 5 else t1  # noqa: PLR2004 - the last block's first activation feeds conv_cat
        lib.conv(y, *_conv_args(block.c1_r), a, silu=True)
        lib.conv(a, *_conv_args(block.c2_r), t2, silu=True)
        y = lib.conv(t2, *_conv_args(block.c3_r), out, gate=y)  # each element's gate read before it is written
    lib.conv(y, *_conv_args(m.conv_2), mid, scale=1.0)  # leaky slope 1: bias only


def _span_packed(m: SPAN, x: torch.Tensor) -> torch.Tensor:
    """`_span` on `sr_conv`: bias + SiLU and the gated residual in the conv epilogues, no torch.cat.

    conv_1's bias add stores into its slice; conv_cat (1 x 1, cuDNN) with its bias fused; the upsampler conv on
    `sr_conv` when its channels are 8-aligned (x4); each buffer freed once read.
    """
    n, _, h, w = x.shape
    c = m.conv_2.eval_conv.out_channels
    cat = torch.empty((n, 4 * c, h, w), device=x.device, dtype=x.dtype, memory_format=torch.channels_last)
    _span_features(m, x, cat)
    cc, up = m.conv_cat, m.upsampler[0]
    y = cudnn_hacc.conv_half_acc(cat, cc.weight, cc.bias, cc.padding, cc.stride, cc.dilation, fuse_bias=True)
    del cat
    if up.out_channels % 8:
        return m.upsampler(y)
    out = y.new_empty((n, h, w, up.out_channels)).permute(0, 3, 1, 2)
    sr_conv.load(x.device).conv(y, up.weight, up.get_parameter("bias"), out, scale=1.0)
    del y
    return F.pixel_shuffle(out, m.upsampler[1].upscale_factor)


def _packable(net: SPAN) -> bool:
    """Every 3 x 3 conv on the feature maps has no LeakyReLU and 8-aligned channels (the release models)."""
    convs = [
        net.conv_2,
        *(
            getattr(b, f"c{i}_r")
            for b in (net.block_1, net.block_2, net.block_3, net.block_4, net.block_5, net.block_6)
            for i in (1, 2, 3)
        ),
    ]
    return all(
        not cv.has_relu
        and cv.eval_conv.in_channels % 8 == 0
        and cv.eval_conv.out_channels % 8 == 0
        and cv.eval_conv.out_channels == net.conv_2.eval_conv.out_channels
        for cv in convs
    )


class Kernels(Portable):
    """float16, channels-last, fp16-accumulate convolutions (`cudnn_hacc`)."""

    module = Runner.module  # fp16-accumulate convolutions are cuDNN plans, not exportable operators

    def __init__(self, ctx: Context) -> None:
        """Build the network and route its convolutions through `cudnn_hacc`."""
        super().__init__(ctx)
        cudnn_hacc.load(ctx.device)
        sr_ops.load(ctx.device)
        # sr_conv when the shapes allow: bias + SiLU / the gated residual in the conv epilogues, conv_cat's inputs
        # written in place (span-x2 512^2: 12.04 -> 9.03 ms, bit-identical)
        if _packable(self.net):
            sr_conv.load(ctx.device)
            override(self.net, _span_packed)
        else:
            override(self.net, _span)
        for m in self.net.modules():
            if is_base(m, torch.nn.Conv2d):
                m.weight.data = m.weight.data.contiguous(memory_format=torch.channels_last)
                override(m, _hacc_conv)

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """The upscaled batch."""
        x = image.to(torch.float16).contiguous(memory_format=torch.channels_last)
        with fp16_accumulate():
            return {"image": self.net(x)}


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph ports the hand-written network replaced
GRAPH_RUNNERS = {
    "portable_mlx": mlx_wrap.port(Portable),
    "kernels_mlx": mlx_wrap.port(Portable, kernels_fp16_only=True, cache_mb=512),
}


def from_checkpoint(sd: Mapping[str, torch.Tensor]) -> tuple[str, dict[str, Any], dict[str, Any]] | None:
    """`load(path)`: a SPAN state dict as a variant and its params (feature channels, scale); keys unchanged."""
    if "block_1.c1_r.sk.weight" not in sd or "conv_1.sk.weight" not in sd:
        return None
    first, up = sd["conv_1.sk.weight"], sd.get("upsampler.0.weight")
    scale = round((up.shape[0] / 3) ** 0.5) if up is not None else 0
    problems = []
    if "no_norm" in sd:
        problems.append("no input normalisation (fastforks: the DIV2K mean, x 255)")
    if first.shape[1] != 3 or up is None or up.shape[0] != 3 * scale**2:  # noqa: PLR2004 - RGB
        problems.append("not 3 input and output channels")
    if problems:
        msg = f"SPAN checkpoint with {', '.join(problems)}: not supported"
        raise WeightsError(msg)
    variant = f"span-x{scale}" if scale in {2, 4} else "span-x4"
    return variant, {"scale": scale, "channels": first.shape[0]}, dict(sd)
