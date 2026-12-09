"""Real-ESRGAN Compact runners: `SRVGGNetCompact` and the call of upstream `RealESRGANer.enhance`.

As upstream (`inference_realesrgan.py -n realesr-general-x4v3 -dn 1`, no tiling, `pre_pad` 0): the RGB image in
`[0, 1]` goes through the network and the output is clamped to `[0, 1]`. Upstream runs float16 by default (`--fp32`
for float32). The network is upstream's; on CUDA it runs channels-last.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, cast

import torch

from fastforks._core.checkpoint import load_strict
from fastforks._core.errors import WeightsError
from fastforks._core.half import fp16_accumulate
from fastforks._core.patch import is_base, override
from fastforks.kernels import cudnn_hacc, sr_conv, sr_ops
from fastforks.restoration._runner import Forward, Runner
from fastforks.shared import mlx_wrap

from .net import SRVGGNetCompact
from .params import Params

if TYPE_CHECKING:
    from collections.abc import Mapping

    from fastforks.restoration._runner import Context


def _skeleton(p: Params) -> SRVGGNetCompact:
    """The network of `p` without weights."""
    return SRVGGNetCompact(3, 3, num_feat=p.num_feat, num_conv=p.num_conv, upscale=p.scale, act_type="prelu")


def _network(ctx: Context) -> SRVGGNetCompact:
    """The upstream network with the checkpoint (float32, CPU)."""
    net = _skeleton(ctx.params)
    load_strict(net, ctx.state_dict(key="params"), f"{ctx.variant.ref} checkpoint")
    return net.eval()


class Portable(Runner):
    """Plain PyTorch in the card's dtype, channels-last on CUDA."""

    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.net = _network(ctx)
        self.fmt = torch.channels_last if torch.device(ctx.device).type == "cuda" else torch.contiguous_format
        self.net.eval().to(ctx.device, getattr(torch, ctx.dtype)).to(memory_format=self.fmt)

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """The upscaled batch."""
        return {"image": self.net(image.to(getattr(torch, self.ctx.dtype)).contiguous(memory_format=self.fmt))}

    def module(self) -> torch.nn.Module:
        """The network in the card's dtype."""
        dtype, fmt = getattr(torch, self.ctx.dtype), self.fmt
        return Forward(self.net, lambda net, image: net(image.to(dtype).contiguous(memory_format=fmt)))


def _hacc_conv(conv: torch.nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    return cudnn_hacc.conv_half_acc(x, conv.weight, conv.bias, conv.padding, conv.stride, conv.dilation)  # ty: ignore[invalid-argument-type]


def _compact(m: SRVGGNetCompact, x: torch.Tensor) -> torch.Tensor:
    """The network with each conv + bias (+ PReLU) in one pass and the concluding shuffle and skip fused.

    `sr_conv` with the PReLU (or for the last conv an identity) epilogue on 8-aligned channels, else a bias-free cuDNN
    conv and `sr_ops.bias_activation` (the RGB input conv); the same fp16 rounding.
    """
    y = x
    lib = sr_conv.load(x.device)
    for i in range(0, len(m.body) - 1, 2):
        conv = cast("torch.nn.Conv2d", m.body[i])
        prelu = cast("torch.nn.PReLU", m.body[i + 1])
        bias = conv.get_parameter("bias")
        if y.shape[1] % 8 or conv.out_channels % 8 or prelu.weight.numel() != conv.out_channels:
            y = cudnn_hacc.conv_half_acc(y, conv.weight, None, (1, 1), (1, 1))
            y = sr_ops.bias_activation(y, bias, prelu.weight)
            continue
        n, _, h, w = y.shape
        out = y.new_empty((n, h, w, conv.out_channels)).permute(0, 3, 1, 2)
        y = lib.conv(y, conv.weight, bias, out, prelu=prelu.weight)
    last = cast("torch.nn.Conv2d", m.body[-1])
    if y.shape[1] % 8 or last.out_channels % 8:
        y = last(y)
    else:  # the bias in the epilogue (identity: slope 1)
        n, _, h, w = y.shape
        out = y.new_empty((n, h, w, last.out_channels)).permute(0, 3, 1, 2)
        y = lib.conv(y, last.weight, last.get_parameter("bias"), out, scale=1.0)
    return sr_ops.shuffle_residual(y, x, m.upscale)


class Kernels(Portable):
    """float16, channels-last, fp16-accumulate convolutions (`sr_conv` with the PReLU fused, else `cudnn_hacc`)."""

    module = Runner.module  # fp16-accumulate convolutions are cuDNN plans, not exportable operators

    def __init__(self, ctx: Context) -> None:
        """Build the network and route its convolutions through `cudnn_hacc`."""
        super().__init__(ctx)
        cudnn_hacc.load(ctx.device)
        sr_ops.load(ctx.device)
        sr_conv.load(ctx.device)
        override(self.net, _compact)
        for m in self.net.modules():
            if is_base(m, torch.nn.Conv2d):
                override(m, _hacc_conv)

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """The upscaled batch."""
        x = image.to(torch.float16).contiguous(memory_format=self.fmt)
        with fp16_accumulate():
            return {"image": self.net(x)}


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph ports the hand-written network replaced
GRAPH_RUNNERS = {
    "portable_mlx": mlx_wrap.port(Portable),
    "kernels_mlx": mlx_wrap.port(Portable, cache_mb=512),
}

_BODY = re.compile(r"body\.(\d+)\.(weight|bias)")


def from_checkpoint(sd: Mapping[str, torch.Tensor]) -> tuple[str, dict[str, Any], dict[str, Any]] | None:
    """`load(path)`: an `SRVGGNetCompact` state dict (Real-ESRGAN Compact) as a variant and params; keys unchanged."""
    first = sd.get("body.0.weight")
    if first is None or first.ndim != 4 or not all(_BODY.fullmatch(k) for k in sd):  # noqa: PLR2004 - a conv
        return None
    convs = sorted(int(m.group(1)) for k, v in sd.items() if (m := _BODY.fullmatch(k)) and v.ndim == 4)  # noqa: PLR2004
    last = sd[f"body.{convs[-1]}.weight"]
    scale = round((last.shape[0] / 3) ** 0.5)
    problems = []
    if convs != list(range(0, 2 * len(convs) - 1, 2)):
        problems.append("not alternating convs and activations")
    if "body.1.weight" not in sd:
        problems.append("activations without parameters (fastforks: PReLU)")
    if first.shape[1] != 3 or last.shape[0] != 3 * scale**2:  # noqa: PLR2004 - RGB
        problems.append("not 3 input and output channels")
    if problems:
        msg = f"SRVGGNetCompact checkpoint with {', '.join(problems)}: not supported"
        raise WeightsError(msg)
    params = {"scale": scale, "num_feat": first.shape[0], "num_conv": len(convs) - 2}
    return "realesr-general-x4v3", params, dict(sd)
