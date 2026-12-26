"""HED runners: weights -> network and the portable forward pass.

Inference as controlnet_aux's `HEDdetector` (ComfyUI's "HED Soft-Edge Lines"): the image resized to the detect size
(`edges._runner.to_detect`), as 0..255 floats (the network subtracts its own learned mean), the five side outputs
resized to the detect size (bilinear, OpenCV's `INTER_LINEAR`), averaged, sigmoid; `safe` quantizes as upstream's
`safe_step` (3 levels); then resized to the input size (bilinear). Upstream's `scribble` mode is not ported.

`portable`: upstream's modules in plain PyTorch, fp32 or fp16 (channels-last on CUDA). `kernels` (fp16 CUDA): the
detect resize on CUDA, `x - norm` packed to 8 channels, each 3x3 conv with its bias and ReLU one `fvm_conv`
`conv_fused`, `fvm_conv` max pools (network at 512 x 896 6.90 -> 4.66 ms, RTX 5060 Ti).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fastforks._core.layout import conv_layout
from fastforks._optimize import conv_ops
from fastforks.edges._runner import Forward, Runner, safe_step, to_detect, to_detect_cuda, to_input
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import TunableImageStage

from .net import ControlNetHED_Apache2
from .params import Params

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fastforks.edges._runner import Context


class Portable(TunableImageStage[torch.Tensor], Runner):
    """Upstream's network in plain PyTorch, float32 or float16 (channels-last on CUDA)."""

    Params = Params
    dtypes = ("float32", "float16")

    _detect = staticmethod(to_detect)

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.dtype = getattr(torch, ctx.dtype)
        net = ControlNetHED_Apache2()
        net.load_state_dict(ctx.state_dict())
        fmt = conv_layout(ctx.device)
        self.cl = fmt is torch.channels_last
        self.net = net.eval().to(ctx.device, self.dtype).to(memory_format=fmt)

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Soft edge map `[B, H, W]` of `[B, 3, H, W]` RGB in `[0, 1]`."""
        x = self._detect(image, self.ctx.params.short_side)
        return {"edges": to_input(self._net(x), image)}

    def _forward_crop(self, x: torch.Tensor) -> torch.Tensor:

        size = x.shape[-2:]
        sides = self._sides(x)
        acc = sides[0][:, 0].float()
        for e in sides[1:]:
            acc = acc + F.interpolate(e.float(), size, mode="bilinear", align_corners=False)[:, 0]
        edge = torch.sigmoid(acc / len(sides))
        if self.ctx.params.safe:
            edge = safe_step(edge)
        return edge

    def _sides(self, x: torch.Tensor) -> Sequence[torch.Tensor]:
        """The five side outputs `[B, 1, h, w]` (h, w halved per block) of the detect-size levels `x`."""
        if self.cl:
            x = x.contiguous(memory_format=torch.channels_last)
        return self.net(x.to(self.dtype))

    def module(self) -> torch.nn.Module:
        """The network with its pre- and post-processing: `[B, 3, H, W]` in `[0, 1]` -> edges `[B, H, W]`."""
        return Forward(self.net, lambda _net, image: self(image)["edges"])


class _Net:
    """The network on `fvm_conv` (fp16 channels-last): bias + ReLU in each conv's epilogue."""

    def __init__(self, net: ControlNetHED_Apache2) -> None:
        """Use `net`'s channels-last weights; the first conv's input channels zero-padded to 8."""
        self.norm = net.norm.float()
        self.blocks = []
        for i in range(1, 6):
            blk = getattr(net, f"block{i}")
            convs = [(c.weight, c.bias) for c in blk.convs]
            if i == 1:
                w = convs[0][0]
                w8 = w.new_zeros(w.shape[0], 8, *w.shape[2:]).contiguous(memory_format=torch.channels_last)
                w8[:, :3] = w
                convs[0] = (w8, convs[0][1])
            self.blocks.append((convs, blk.projection))

    def __call__(self, x: torch.Tensor) -> list[torch.Tensor]:
        """`Portable._sides` of the float32 levels `x`."""
        h = conv_ops.input_nhwc8(x - self.norm)
        sides = []
        for i, (convs, projection) in enumerate(self.blocks):
            if i:
                h = conv_ops.maxpool(h, (2, 2), (2, 2), (0, 0))
            for w, b in convs:
                h = conv_ops.conv_fused(h, w, b, None, (1, 1), (1, 1), conv_ops.RELU)
            sides.append(projection(h))
        return sides


class Kernels(Portable):
    """The detect resize on CUDA; fp16 CUDA: the network on `fvm_conv` (`_Net`)."""

    module = Runner.module

    _detect = staticmethod(to_detect_cuda)

    def __init__(self, ctx: Context) -> None:
        """The network, and its `fvm_conv` form for fp16 CUDA."""
        super().__init__(ctx)
        with torch.no_grad():
            self.fast = _Net(self.net) if self.dtype == torch.float16 and self.cl else None

    def _sides(self, x: torch.Tensor) -> Sequence[torch.Tensor]:
        """`Portable._sides`, on `fvm_conv` for fp16 CUDA."""
        return super()._sides(x) if self.fast is None else self.fast(x)


def _skeleton() -> ControlNetHED_Apache2:
    """The network without its checkpoint."""
    return ControlNetHED_Apache2()


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaces
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(Portable, half_wino_f32=True)}
