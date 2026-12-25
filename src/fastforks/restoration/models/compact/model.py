"""Real-ESRGAN Compact runners: `SRVGGNetCompact` and the call of upstream `RealESRGANer.enhance`.

As upstream (`inference_realesrgan.py -n <variant> -dn <denoise>`, no tiling, `pre_pad` 0): the RGB image in `[0, 1]`
goes through the network and the output is clamped to `[0, 1]`. Upstream runs float16 by default (`--fp32`
for float32). The network is upstream's; on CUDA it runs channels-last.
"""

from __future__ import annotations

import dataclasses
import re
from typing import TYPE_CHECKING, Any, cast

import torch

from fastforks._core.checkpoint import load_strict
from fastforks._core.errors import OptionsError, WeightsError
from fastforks._core.patch import override
from fastforks.kernels import cudnn_hacc, sr_conv, sr_ops
from fastforks.restoration._runner import Forward, Runner
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import TunableUpscaler

from .net import SRVGGNetCompact
from .params import Params

if TYPE_CHECKING:
    from collections.abc import Mapping

    from fastforks.restoration._runner import Context


def _skeleton(p: Params) -> SRVGGNetCompact:
    """The network of `p` without weights."""
    return SRVGGNetCompact(3, 3, num_feat=p.num_feat, num_conv=p.num_conv, upscale=p.scale, act_type="prelu")


def _state(ctx: Context) -> Mapping[str, torch.Tensor]:
    """The checkpoint; `denoise` below 1 mixes in the weak-denoise model's weights as upstream's `dni`."""
    denoise = ctx.params.denoise
    if denoise == 1:
        return ctx.state_dict(key="params")
    if ctx.variant.id != "realesr-general-x4v3" or ctx.user_weights is not None:
        msg = "denoise mixes the released weights of realesr-general-x4v3 with a second file: only for that model"
        raise OptionsError(msg)
    weak = next(v for v in ctx.card.variants if v.id == "realesr-general-wdn-x4v3")
    other = dataclasses.replace(ctx, variant=weak).state_dict(key="params")
    return {k: denoise * v + (1 - denoise) * other[k] for k, v in ctx.state_dict(key="params").items()}


def _network(ctx: Context) -> SRVGGNetCompact:
    """The upstream network with the checkpoint (float32, CPU)."""
    net = _skeleton(ctx.params)
    load_strict(net, _state(ctx), f"{ctx.variant.ref} checkpoint")
    return net.eval()


class Portable(TunableUpscaler[SRVGGNetCompact], Runner):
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
        return {"image": self._net(image.to(getattr(torch, self.ctx.dtype)).contiguous(memory_format=self.fmt))}

    def module(self) -> torch.nn.Module:
        """The network in the card's dtype."""
        dtype, fmt = getattr(torch, self.ctx.dtype), self.fmt
        return Forward(self.net, lambda net, image: net(image.to(dtype).contiguous(memory_format=fmt)))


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
    """float16, channels-last, fused convolutions (`sr_conv` with the PReLU fused, else `cudnn_hacc`)."""

    module = Runner.module  # our kernels are not exportable operators

    def __init__(self, ctx: Context) -> None:
        """Build the network and route its convolutions through `cudnn_hacc`."""
        super().__init__(ctx)
        self._capture_after = cudnn_hacc.capture_after()
        cudnn_hacc.load(ctx.device)
        sr_ops.load(ctx.device)
        sr_conv.load(ctx.device)
        override(self.net, _compact)
        cudnn_hacc.route_convs(self.net.modules())

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """The upscaled batch."""
        x = image.to(torch.float16).contiguous(memory_format=self.fmt)
        return {"image": self._net(x)}


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph ports the hand-written network replaced
GRAPH_RUNNERS = {
    "portable_mlx": mlx_wrap.port(Portable),
    "kernels_mlx": mlx_wrap.port(Portable, cache_mb=512),
}

ANIME_CONVS = 16  # fixed: `num_conv` of realesr-animevideov3, told from the checkpoint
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
    variant = "realesr-animevideov3" if params["num_conv"] == ANIME_CONVS else "realesr-general-x4v3"
    return variant, params, dict(sd)
