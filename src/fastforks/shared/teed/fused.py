"""TED's channels-last fp16 forward on the `smish` kernels.

Bias-free convs, the biases fused into Smish / pooling / sum kernels, DoubleFusion + edge map + `safe_step` in
one kernel (`smish.Head`).

Shared by the TEED and AnyLine (MTEED) kernels runners; the same fp16 roundings as the portable modules.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F

from fastforks.kernels import cudnn_hacc, smish

from .net.Xsmish import Smish

if TYPE_CHECKING:
    from .net import TED

__all__ = ["FusedTED"]


class FusedTED:
    """`net` (eval, fp16, on CUDA) prepared for `__call__`: channels-last weights, Smish kernels, the fused head."""

    def __init__(self, net: TED, device: torch.device) -> None:
        """Swap the Smish modules (the fallback path for sides not multiples of 4) and build the head."""
        for name, module in list(net.named_modules(remove_duplicate=False)):
            if isinstance(module, Smish):
                net.set_submodule(name, smish.Activation(device))
        self.net = net.to(memory_format=torch.channels_last)
        cudnn_hacc.load(device)
        for module in net.modules():
            if isinstance(module, torch.nn.ConvTranspose2d):
                cudnn_hacc.fuse_deconv(module)
        self.head = smish.Head(net.block_cat, device)
        ups = (net.up_block_1, net.up_block_2, net.up_block_3)
        self.out_bias = torch.cat([cast("torch.Tensor", u.features[-1].bias).detach() for u in ups])

    def __call__(self, x: torch.Tensor, safe_steps: int) -> torch.Tensor:
        """`safe_step(edge_map(net(x)), safe_steps)` `[B, h, w]` of `[B, 3, h, w]`, sides multiples of 4."""
        n = self.net
        x = x.to(n.block_1.conv1.weight.dtype, memory_format=torch.channels_last)
        block_1 = smish.bias_act(
            _conv(n.block_1.conv2, smish.bias_act(_conv(n.block_1.conv1, x), n.block_1.conv1.bias, mode=1)),
            n.block_1.conv2.bias,
            mode=1,
        )
        block_2 = _conv(n.block_2.conv1, block_1)
        block_2 = smish.bias_act(
            _conv(n.block_2.conv2, smish.bias_act(block_2, n.block_2.conv1.bias, mode=1)), n.block_2.conv2.bias
        )
        block_2_down, add = smish.pool_add_smish(
            block_2, _conv(n.side_1.conv, block_1), cast("torch.Tensor", n.side_1.conv.bias)
        )
        dense = cast("torch.nn.Module", n.dblock_3.denselayer1)
        conv1, conv2 = cast("torch.nn.Conv2d", dense.conv1), cast("torch.nn.Conv2d", dense.conv2)
        new = _conv(conv2, smish.bias_act(_conv(conv1, add), conv1.bias, mode=1))
        pre = n.pre_dense_3.conv
        block_3 = smish.bias_act(new, conv2.bias, _conv(pre, block_2_down), pre.bias, mode=2)
        outputs = [_up(n.up_block_1, block_1), _up(n.up_block_2, block_2), _up(n.up_block_3, block_3)]
        return self.head(outputs, self.out_bias, safe_steps)


def _conv(m: torch.nn.Conv2d | torch.nn.ConvTranspose2d, x: torch.Tensor) -> torch.Tensor:
    """`m(x)` without its bias."""
    padding = cast("tuple[int, int]", m.padding)
    if isinstance(m, torch.nn.ConvTranspose2d):
        if hasattr(m, "_deconv"):  # `cudnn_hacc.fuse_deconv`
            return m._deconv(x)  # noqa: SLF001
        return F.conv_transpose2d(x, m.weight, None, m.stride, padding, m.output_padding, m.groups, m.dilation)
    if m.in_channels % 8:
        return F.conv2d(x, m.weight, None, m.stride, padding, m.dilation, m.groups)
    return cudnn_hacc.conv_half_acc(x, m.weight, None, padding, m.stride)


def _up(block: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """`UpConvBlock` (1 x 1 conv, Smish, transposed conv per step) without the last bias (the head adds it)."""
    layers = list(cast("torch.nn.Sequential", block.features))
    for i in range(0, len(layers), 3):
        conv, _, up = cast("tuple[torch.nn.Conv2d, Smish, torch.nn.ConvTranspose2d]", layers[i : i + 3])
        if i:
            x = smish.bias_act(x, cast("torch.nn.ConvTranspose2d", layers[i - 1]).bias)
        x = _conv(up, smish.bias_act(_conv(conv, x), conv.bias, mode=1))
    return x
