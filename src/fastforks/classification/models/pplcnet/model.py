"""PP-LCNet doc orientation: PaddleX's Paddle inference weights loaded into timm's `lcnet_100`.

The two networks are the same PP-LCNet x1.0 (Cui et al. 2021): a 3 x 3 stem, 13 depthwise-separable blocks with hard
swish (squeeze-excite with a hard sigmoid gate in the last two), global average pooling, a 1 x 1 convolution to 1280
channels with hard swish and a linear head. Paddle numbers its layers per type in creation order, which is timm's
module order (stem, then per block depthwise conv, squeeze-excite, pointwise conv, then the head), so the parameters
map by type and position (`fastforks.shared.paddle_params`, every shape checked). Paddle's inference-time dropout
scaling is folded into the head (`DROPOUT`). The exported Paddle program ends in
a softmax: the runner returns its log (log-softmax of the head), which are logits of the same probabilities.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from fastforks._core.checkpoint import load_strict
from fastforks._core.labels import label_set
from fastforks.shared import libnet
from fastforks.shared.paddle_params import read, state_dict

if TYPE_CHECKING:
    from fastforks._core.runner import Context

# PaddleClas `PPLCNet` drops out before the head with p = 0.2 in mode "downscale_in_infer" (the exported program's
# `dropout` op): at inference the features are scaled by 1 - p, folded here into the linear head's weight
DROPOUT = 0.2  # fixed: the exported program's dropout p


class LogSoftmax(torch.nn.Module):
    """The timm network followed by a log-softmax (the Paddle program's softmax, in log space)."""

    def __init__(self, net: torch.nn.Module) -> None:
        """Wrap `net`."""
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Log-probabilities in the input's dtype."""
        return torch.log_softmax(self.net(x).float(), dim=-1).to(x.dtype)


def layers(net: torch.nn.Module) -> dict[str, list[tuple[str, torch.nn.Module]]]:
    """The convolutions, BatchNorms (timm's `BatchNormAct2d` too) and linear layers in module order, by Paddle type."""
    kinds = {"conv2d": torch.nn.Conv2d, "batch_norm2d": torch.nn.BatchNorm2d, "linear": torch.nn.Linear}
    return {k: [(n, m) for n, m in net.named_modules() if isinstance(m, t)] for k, t in kinds.items()}


def network(ctx: Context) -> torch.nn.Module:
    """The timm PP-LCNet with the Paddle weights and the log-softmax head (CPU, eval)."""
    program, params = ctx.weights()
    classes = len(label_set(ctx.variant.output_info["label_set"]))
    # PaddleClas `PPLCNet.last_conv` has no bias (timm default: head_bias=True)
    net = libnet.timm().create_model(ctx.params.arch, pretrained=False, num_classes=classes, head_bias=False)
    arrays = state_dict(read(program, params), layers(net))
    state = {k: torch.from_numpy(v.copy()) for k, v in arrays.items()}
    load_strict(net, state, f"{ctx.variant.ref} weights", not_in_checkpoint=("num_batches_tracked",))
    with torch.no_grad():
        net.get_classifier().weight.mul_(1 - DROPOUT)
    return LogSoftmax(net.eval()).eval()


class Portable(libnet.Portable):
    """Plain PyTorch through `fastforks._optimize`."""

    network = staticmethod(network)


class Kernels(libnet.Kernels):
    """Our kernels through `fastforks._optimize`."""

    network = staticmethod(network)


class Mlx(libnet.Mlx):
    """The network written out in MLX (`libnet.mlx_effnet`), its log-softmax in float32."""

    network = staticmethod(network)


RUNNERS = {"portable": Portable, "kernels": Kernels, "portable_mlx": Mlx, "kernels_mlx": Mlx}
