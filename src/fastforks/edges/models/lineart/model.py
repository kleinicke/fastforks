"""Line art runners: weights -> network and the portable forward pass.

Inference as controlnet_aux's `LineartDetector` (ComfyUI's "Realistic Lineart"): the image resized to the detect size
(`edges._runner.to_detect`), divided by 255, the generator's sigmoid map, inverted (upstream: `255 - map` of the
8-bit map; here float, 1 = line) and resized to the input size (bilinear). `lineart-coarse` is the coarse model.

`portable`: upstream's modules in plain PyTorch, fp32 or fp16. On Apple MLX both modes are
`mlx.py` (`mlx_net`: the generator in `mlx.core` operations).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from fastforks._core.patch import override
from fastforks.edges._ops import to_detect_exact_cuda
from fastforks.edges._runner import Forward, Runner, to_detect, to_input
from fastforks.kernels import cv_resample
from fastforks.kernels.vol_norm import prepare_image_norms
from fastforks.shared import cnn_kernels, mlx_wrap
from fastforks.shared.cuda_graphs import TunableImageStage

from .net import Generator
from .params import Params

if TYPE_CHECKING:
    from fastforks.edges._runner import Context


class Portable(TunableImageStage[torch.Tensor], Runner):
    """Upstream's generator in plain PyTorch, float32 or float16."""

    _detect = staticmethod(to_detect)
    Params = Params
    dtypes = ("float32", "float16")

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.dtype = getattr(torch, ctx.dtype)
        net = Generator(3, 1, 3)
        net.load_state_dict(ctx.state_dict())
        self.net = net.eval().to(ctx.device, self.dtype)  # NCHW: channels-last is 25-40 % slower (instance norm)

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Line map `[B, H, W]` of `[B, 3, H, W]` RGB in `[0, 1]`."""
        x = self._detect(image, self.ctx.params.short_side) / 255
        return {"edges": to_input(self._net(x.to(self.dtype)), image)}

    def _forward_crop(self, x: torch.Tensor) -> torch.Tensor:
        y = self.net(x)[:, 0].float()
        return 1 - y

    def module(self) -> torch.nn.Module:
        """The network with its pre- and post-processing: `[B, 3, H, W]` in `[0, 1]` -> edges `[B, H, W]`."""
        return Forward(self.net, lambda _net, image: self(image)["edges"])


def _last(m: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - the head with its float32 `w`, `b`
    return cv_resample.conv7_to1_sigmoid(x, m.w, m.b)


class Kernels(Portable):
    """Channels-last convolutions with fused instance normalization and channels-last reflection padding."""

    module = Runner.module
    _detect = staticmethod(to_detect_exact_cuda)

    def __init__(self, ctx: Context) -> None:
        """Fuse the image instance norms and their adjacent ReLUs."""
        super().__init__(ctx)
        prepare_image_norms(self.net, ctx.device)
        cnn_kernels.load(ctx.device)
        cnn_kernels.prepare_convs(self.net)
        cnn_kernels.patch_reflection_pads(self.net)
        head = self.net.model4
        conv = head[1]
        if (
            ctx.device.type == "cuda"
            and isinstance(head[-1], torch.nn.Sigmoid)
            and isinstance(conv, torch.nn.Conv2d)
            and conv.bias is not None
            and conv.out_channels == 1
            and conv.weight.shape[1:] == (64, 7, 7)
        ):
            # prepare_convs zero-pads the fp16 weights to 8 output channels: the first is the conv's
            head.w = conv.weight[:1].detach().float().permute(0, 2, 3, 1).reshape(-1).contiguous()
            head.b = conv.bias[:1].detach().float().contiguous()
            # pad + 64 -> 1 7x7 conv + sigmoid in one kernel (512 x 896, Jetson Orin: cuDNN ~16 ms)
            override(head, _last)


RUNNERS = {"portable": Portable, "kernels": Kernels}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable)}
