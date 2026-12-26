"""RealPLKSR runners: neosr's `realplksr` network and its test call (`net(lq)`, clamped to `[0, 1]`).

The network is upstream's (eval path: the large-kernel conv writes into the first channels in place); on CUDA it runs
channels-last. GroupNorm's group count is not stored in a checkpoint: 4, neosr's and spandrel's default.

GroupNorm runs through `fastforks.shared.group_norm.group_norm_stats` at every size (it also wins at 128-192 px):
PyTorch's channels-last GroupNorm took 4.2 ms per block at 512 x 512 (40 % of the network), this 0.6 ms; the result
is within fp16 rounding of float32 GroupNorm.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import torch

from fastforks._core.checkpoint import load_strict
from fastforks._core.errors import WeightsError
from fastforks._core.layout import conv_layout
from fastforks._core.patch import override
from fastforks._optimize import conv_ops
from fastforks.kernels import cudnn_hacc
from fastforks.restoration._runner import Forward, Runner
from fastforks.shared.cuda_graphs import TunableUpscaler
from fastforks.shared.group_norm import fast_group_norms, group_norm_add_

from .net import realplksr
from .net.realplksr_arch import EA, PLKBlock
from .params import Params

if TYPE_CHECKING:
    from collections.abc import Mapping

    from fastforks.restoration._runner import Context


def _skeleton(p: Params) -> realplksr:
    """The vendored network of `p` without weights."""
    return realplksr(
        dim=p.dim,
        n_blocks=p.n_blocks,
        upscaling_factor=p.scale,
        kernel_size=p.kernel_size,
        split_ratio=p.split_ratio,
        use_ea=p.use_ea,
    )


def _network(ctx: Context) -> realplksr:
    """The vendored network with the checkpoint loaded (float32, CPU, eval)."""
    net = _skeleton(ctx.params)
    load_strict(net, ctx.state_dict(), f"{ctx.variant.ref} checkpoint")
    return net.eval()


class Portable(TunableUpscaler[realplksr], Runner):
    """Plain PyTorch in the card's dtype, channels-last on CUDA."""

    dtypes = ("float32", "float16", "bfloat16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.net = _network(ctx)
        self.fmt = conv_layout(ctx.device)
        self.net.eval().to(ctx.device, getattr(torch, ctx.dtype)).to(memory_format=self.fmt)
        fast_group_norms(self.net, always=True)

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """The upscaled batch."""
        return {"image": self._net(image.to(getattr(torch, self.ctx.dtype)).contiguous(memory_format=self.fmt))}

    def module(self) -> torch.nn.Module:
        """The network in the card's dtype."""
        dtype, fmt = getattr(torch, self.ctx.dtype), self.fmt
        return Forward(self.net, lambda net, image: net(image.to(dtype).contiguous(memory_format=fmt)))


def _large_kernel(m: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - a `PLKConv2d`
    """`PLKConv2d.forward`, in place, from a packed copy of the channels it reads.

    Neighbouring pixels then share cache lines: 0.26 instead of 0.36 ms (16 of 64 channels, 256 x 256).
    """
    conv, part = m.conv, x[:, : m.idx]
    if not cudnn_hacc.fits_fused(conv.weight.shape, conv.dilation, conv.padding, conv.stride):
        return m(x)
    packed = part.contiguous(memory_format=torch.channels_last)
    conv_ops.conv_fused(packed, conv.weight, conv.bias, None, conv.padding, conv.stride, 0, out=part)
    return x


def _block(m: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - a `PLKBlock`
    """`PLKBlock.forward`: the activations and the gate in the convs' passes, the skip in the GroupNorm's last one."""
    first, _, second = m.channel_mixer
    y = second(cudnn_hacc.module_conv(first, x, act=conv_ops.MISH))
    y = _large_kernel(m.lk, y)
    if isinstance(m.attn, EA) and y.shape[1] % 8 == 0:
        conv = m.attn.f[0]
        y = conv_ops.conv_fused(y, conv.weight, conv.bias, None, conv.padding, conv.stride, conv_ops.SIGMOID, times=y)
    else:
        y = m.attn(y)
    return group_norm_add_(m.norm, m.refine(y), x)


class Kernels(Portable):
    """float16, channels-last, fused convolutions (`cudnn_hacc`)."""

    module = Runner.module  # our kernels are not exportable operators

    def __init__(self, ctx: Context) -> None:
        """Build the network and route its convolutions through `cudnn_hacc`."""
        super().__init__(ctx)
        self._capture_after = cudnn_hacc.capture_after()
        cudnn_hacc.load(ctx.device)
        cudnn_hacc.route_convs(self.net.modules())
        for m in self.net.modules():
            if isinstance(m, PLKBlock):
                override(m, _block)

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """The upscaled batch."""
        x = image.to(torch.float16).contiguous(memory_format=self.fmt)
        return {"image": self._net(x)}


RUNNERS = {"portable": Portable, "kernels": Kernels}

_BLOCK = re.compile(r"feats\.(\d+)\.lk\.conv\.weight")


def from_checkpoint(sd: Mapping[str, torch.Tensor]) -> tuple[str, dict[str, Any], dict[str, Any]] | None:
    """`load(path)`: a neosr `realplksr` state dict as a variant and its params; keys unchanged."""
    if "feats.0.weight" not in sd or "feats.1.lk.conv.weight" not in sd or "feats.1.channel_mixer.0.weight" not in sd:
        return None
    first, lk = sd["feats.0.weight"], sd["feats.1.lk.conv.weight"]
    blocks = sum(1 for k in sd if _BLOCK.fullmatch(k))
    last = sd.get(f"feats.{blocks + 2}.weight")  # after the blocks and the dropout
    scale = round((last.shape[0] / 3) ** 0.5) if last is not None else 0
    problems = []
    if "to_img.init_pos" in sd:
        problems.append("a DySample upsampler (fastforks: pixel shuffle)")
    if "feats.1.layer_norm.bias" in sd or "feats.1.norm.weight" not in sd:
        problems.append("no GroupNorm (fastforks: neosr's GroupNorm blocks)")
    if first.shape[1] != 3 or last is None or last.shape[0] != 3 * scale**2:  # noqa: PLR2004 - RGB
        problems.append("not 3 input and output channels")
    if problems:
        msg = f"RealPLKSR checkpoint with {', '.join(problems)}: not supported"
        raise WeightsError(msg)
    params = {
        "scale": scale,
        "dim": first.shape[0],
        "n_blocks": blocks,
        "kernel_size": lk.shape[-1],
        "split_ratio": lk.shape[0] / first.shape[0],
        "use_ea": "feats.1.attn.f.0.weight" in sd,
    }
    return "realplksr-nomoswebphoto-x4", params, dict(sd)
