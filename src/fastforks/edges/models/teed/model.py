"""TEED runners: weights -> network and the portable forward pass.

Inference as controlnet_aux's `TEEDdetector` (ComfyUI's "TEED Soft-Edge Lines"): the image resized to the detect size
(`edges._runner.to_detect`), as 0..255 floats, the four outputs resized to the detect size (bilinear, OpenCV's
`INTER_LINEAR`), the sigmoid of their mean (`fastforks.shared.teed.edge_map`), `safe_step(edge, safe_steps)`, then
resized to the input size (bilinear).

`portable`: upstream's modules in plain PyTorch, fp32 or fp16.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fastforks.edges._runner import Forward, Runner, safe_step, to_detect, to_detect_cuda, to_input
from fastforks.kernels import smish
from fastforks.shared import mlx_wrap
from fastforks.shared.cuda_graphs import SmallShapeGraphs
from fastforks.shared.teed import TED, edge_map
from fastforks.shared.teed.net.Xsmish import Smish

from .params import Params

if TYPE_CHECKING:
    from fastforks.edges._runner import Context


class Portable(Runner):
    """Upstream's network in plain PyTorch, float32 or float16."""

    # images per network call: launch bound (RTX 5060 Ti, Windows, fp16, 8 images, ms per image: 512 px 3.5 -> 2.0,
    # 1024 px 4.8 -> 2.7); the network runs at the detect size, so memory per image does not grow with the input
    batch = 16

    Params = Params
    dtypes = ("float32", "float16")

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.dtype = getattr(torch, ctx.dtype)
        net = TED()
        net.load_state_dict(ctx.state_dict())
        # NCHW: channels-last measured 20-30 % slower and +20 % memory at 1024 px (RTX 5060 Ti)
        self.net = net.eval().to(ctx.device, self.dtype)

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Soft edge map `[B, H, W]` of `[B, 3, H, W]` RGB in `[0, 1]`."""
        return {"edges": to_input(self._edges(to_detect(image, self.ctx.params.short_side)), image)}

    def _edges(self, x: torch.Tensor) -> torch.Tensor:
        """The edge map `[B, h, w]` at the detect size of `x` `[B, 3, h, w]` in 0..255."""
        edge = edge_map(self.net(x.to(self.dtype)))
        if self.ctx.params.safe_steps:
            edge = safe_step(edge, self.ctx.params.safe_steps)
        return edge

    def module(self) -> torch.nn.Module:
        """The network with its pre- and post-processing: `[B, 3, H, W]` in `[0, 1]` -> edges `[B, H, W]`."""
        return Forward(self.net, lambda _net, image: self(image)["edges"])


# kernels replays a CUDA graph up to this many images x H x W at the network size: launch bound (RTX 5060 Ti,
# Windows, fp16: one 512 px image 2.97 -> 1.71 ms, 1024 x 768 3.5 -> 2.6);
# batches beyond it gain nothing (the batch amortizes the launches)
GRAPH_PIXELS = 4 * 512 * 512  # fixed: a speed threshold, not the architecture


class Kernels(Portable):
    """TED in channels-last fp16: bias-free cuDNN convs with the bias adds fused into Smish / pooling / sum kernels,
    DoubleFusion + edge map + `safe_step` in one kernel, the CUDA detector input and bilinear resize.

    The same fp16 roundings as portable. 1080 x 1920 fp16, RTX 5060 Ti: 3.77 -> see results/kgap/2026-12-02_teed_uvdoc.md
    (the NCHW body, cuDNN's depthwise fusion convs and ~40 elementwise launches were slower than torch.compile).
    """

    module = Runner.module

    def __init__(self, ctx: Context) -> None:
        """Channels-last weights (cuDNN's fp16 convs run NHWC) and the fused kernels."""
        super().__init__(ctx)
        for name, module in list(self.net.named_modules(remove_duplicate=False)):
            if isinstance(module, Smish):  # the fallback path for sides not multiples of 4
                self.net.set_submodule(name, smish.Activation(ctx.device))
        self.net.to(memory_format=torch.channels_last)
        self.head = smish.Head(self.net.block_cat, ctx.device)
        ups = (self.net.up_block_1, self.net.up_block_2, self.net.up_block_3)
        self.out_bias = torch.cat([u.features[-1].bias.detach() for u in ups])
        self.graphs = SmallShapeGraphs(self._run, pixels=GRAPH_PIXELS, enabled=ctx.params.cuda_graphs)

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """`Portable.__call__` with the CUDA resizes."""
        edges = self.graphs(to_detect_cuda(image, self.ctx.params.short_side))
        h, w = image.shape[-2:]
        return {"edges": edges if edges.shape[-2:] == (h, w) else smish.bilinear(edges, h, w)}

    def release_graphs(self) -> None:
        """Release the CUDA graphs and their pool."""
        self.graphs.release()

    def _edges(self, x: torch.Tensor) -> torch.Tensor:
        """`Portable._edges`, from a CUDA graph for a small repeated shape."""
        return self.graphs(x)

    def _run(self, x: torch.Tensor) -> torch.Tensor:
        """`TED.forward` + `Portable._edges`, fused."""
        if x.shape[-2] % 4 or x.shape[-1] % 4:  # the outputs need portable's resizes
            return Portable._edges(self, x.contiguous(memory_format=torch.channels_last))
        n = self.net
        x = x.to(self.dtype, memory_format=torch.channels_last)
        block_1 = smish.bias_act(_conv(n.block_1.conv2, smish.bias_act(_conv(n.block_1.conv1, x), n.block_1.conv1.bias,
                                                                       mode=1)), n.block_1.conv2.bias, mode=1)
        block_2 = _conv(n.block_2.conv1, block_1)
        block_2 = smish.bias_act(_conv(n.block_2.conv2, smish.bias_act(block_2, n.block_2.conv1.bias, mode=1)),
                                 n.block_2.conv2.bias)
        block_2_down, add = smish.pool_add_smish(block_2, _conv(n.side_1.conv, block_1), n.side_1.conv.bias)
        dense = n.dblock_3.denselayer1
        new = _conv(dense.conv2, smish.bias_act(_conv(dense.conv1, add), dense.conv1.bias, mode=1))
        pre = n.pre_dense_3.conv
        block_3 = smish.bias_act(new, dense.conv2.bias, _conv(pre, block_2_down), pre.bias, mode=2)
        outputs = [_up(n.up_block_1, block_1), _up(n.up_block_2, block_2), _up(n.up_block_3, block_3)]
        return self.head(outputs, self.out_bias, self.ctx.params.safe_steps)


def _conv(m: torch.nn.Conv2d | torch.nn.ConvTranspose2d, x: torch.Tensor) -> torch.Tensor:
    """`m(x)` without its bias."""
    if isinstance(m, torch.nn.ConvTranspose2d):
        return F.conv_transpose2d(x, m.weight, None, m.stride, m.padding, m.output_padding, m.groups, m.dilation)
    return F.conv2d(x, m.weight, None, m.stride, m.padding, m.dilation, m.groups)


def _up(block: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """`UpConvBlock` (1 x 1 conv, Smish, transposed conv per step) without the last bias (the head adds it)."""
    layers = list(block.features)
    for i in range(0, len(layers), 3):
        conv, _, up = layers[i : i + 3]
        if i:
            x = smish.bias_act(x, layers[i - 1].bias)
        x = _conv(up, smish.bias_act(_conv(conv, x), conv.bias, mode=1))
    return x


class _OneImage(Portable):
    """Portable for the exported-graph MLX port: one image per call, as before batching."""

    batch = 1


RUNNERS = {"portable": Portable, "kernels": Kernels}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaces
GRAPH_RUNNERS = {"portable_mlx": mlx_wrap.port(_OneImage), "kernels_mlx": mlx_wrap.port(_OneImage)}
