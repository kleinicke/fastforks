"""BiSeNet face parsing runner: the vendored network (`net`) with facexlib's `parsing_bisenet.pth`.

Test protocol of face-parsing.PyTorch's `test.py`: the image resized to 512 x 512 (PIL `BILINEAR`), ImageNet
normalisation, `net(x)[0]` (the main head's logits, bilinearly upsampled to 512 x 512 with `align_corners=True` inside
the network). fastforks then resizes the logits to the image size (bilinear, half-pixel centres), as for the other
fixed-size face parsers.

`portable` folds the BatchNorms into the convs, skips the two auxiliary heads (training-only outputs that `test.py`
discards) and runs fp16 channels-last on CUDA. `kernels` runs the convs as fused kernels
(`shared.cnn_kernels`) and replays a CUDA graph per input shape.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from fastforks._core.checkpoint import load_strict
from fastforks._core.patch import override
from fastforks.kernels import cudnn_hacc
from fastforks.segmentation._runner import Forward, Runner, scale
from fastforks.segmentation.models.bisenet.net import BiSeNet
from fastforks.segmentation.models.bisenet.net.bisenet import BasicBlock, ConvBNReLU
from fastforks.shared import mlx_wrap
from fastforks.shared.bn_fold import fold_conv_bn
from fastforks.shared.cnn_kernels import ACT, conv_ep, prepare_generic
from fastforks.shared.cuda_graphs import SmallShapeGraphs
from fastforks.shared.seginfer import resize, target_size, upsample, upsample_argmax

from .params import Params

if TYPE_CHECKING:
    from fastforks.segmentation._runner import Context

_CLASSES = 19  # fixed: the CelebAMask-HQ classes of the checkpoint


def _fold(net: torch.nn.Module) -> None:
    """Fold every `conv -> BatchNorm2d` pair into the conv (float32, in place) and drop the BatchNorm."""
    for parent in list(net.modules()):
        pairs = (("conv", "bn"), ("conv1", "bn1"), ("conv2", "bn2"), ("conv_atten", "bn_atten"), ("0", "1"))
        for c, b in pairs:
            conv, bn = getattr(parent, c, None), getattr(parent, b, None)
            if isinstance(conv, torch.nn.Conv2d) and isinstance(bn, torch.nn.BatchNorm2d):
                w, t = fold_conv_bn(
                    conv.weight.data, None if conv.bias is None else conv.bias.data, bn.weight.data, bn.bias.data,
                    bn.running_mean, bn.running_var, bn.eps, dtype=conv.weight.dtype,
                )  # fmt: skip
                conv.weight.data.copy_(w)
                conv.bias = torch.nn.Parameter(t)
                setattr(parent, b, torch.nn.Identity())
    left = [n for n, m in net.named_modules() if isinstance(m, torch.nn.BatchNorm2d)]
    if left:
        msg = f"BiSeNet: BatchNorms without a conv to fold into: {left}"
        raise AssertionError(msg)


def network(ctx: Context) -> BiSeNet:
    """The checkpoint's network (CPU, float32, eval), BatchNorms folded.

    Raises:
        CheckpointMismatchError: Any missing, unexpected or reshaped tensor.
    """
    net = BiSeNet(num_class=_CLASSES)
    load_strict(net, ctx.state_dict(), f"{ctx.variant.ref} checkpoint")
    net.eval().requires_grad_(requires_grad=False)
    _fold(net)
    return net


def _main_head(net: BiSeNet, x: torch.Tensor) -> torch.Tensor:
    """`net(x)[0]` without the auxiliary heads: logits `[B, 19, h, w]` at the input size."""
    feat8, cp8, _ = net.cp(x)
    out, _ = net.conv_out(net.ffm(feat8, cp8))
    return F.interpolate(out, x.shape[-2:], mode="bilinear", align_corners=True)


class Portable(Runner):
    """Plain PyTorch: float32, or fp16 channels-last on CUDA."""

    dtypes = ("float32", "float16")
    batch = None
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Build the network."""
        super().__init__(ctx)
        self.net = network(ctx).to(ctx.device, ctx.torch_dtype)
        self.fmt = torch.channels_last if ctx.device.type == "cuda" else torch.contiguous_format
        self.net = self.net.to(memory_format=self.fmt)

    def _network(self, x: torch.Tensor) -> torch.Tensor:
        return _main_head(self.net, x)

    def _scores(self, image: torch.Tensor) -> tuple[torch.Tensor, tuple[tuple[int, int], ...]]:
        """Logits at the network size (NCHW) and the resize step to the image size."""
        size = target_size(*image.shape[-2:], self.ctx.params.resize)
        x = scale(resize(image, size, pil=True), self.ctx.io).contiguous(memory_format=self.fmt)
        s = self._network(x.to(next(self.net.parameters()).dtype)).contiguous()
        return s, ((image.shape[-2], image.shape[-1]),)

    def __call__(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        """Logits `[B, 19, H, W]` of a batch."""
        return {"logits": upsample(*self._scores(image))}

    def labels(self, image: torch.Tensor) -> torch.Tensor:
        """Labels `[B, H, W]` of a batch: the argmax of the logits, class chunk by chunk (no full-size logits)."""
        return upsample_argmax(*self._scores(image))

    def module(self) -> torch.nn.Module:
        """The network with its input handling: `[B, 3, H, W]` in `[0, 1]` -> logits `[B, 19, H, W]`."""
        return Forward(self.net, lambda _net, image: self(image)["logits"])


def _conv_relu(m: ConvBNReLU, x: torch.Tensor) -> torch.Tensor:
    return conv_ep(m.conv, x, act=ACT["relu"])


class Kernels(Portable):
    """Run the convolution blocks with fused CUDA kernels."""

    module = Runner.module

    def __init__(self, ctx: Context) -> None:
        """Prepare the convolution blocks for inference."""
        super().__init__(ctx)
        prepare_generic(self.net, ctx.device)
        for m in self.net.modules():
            if isinstance(m, BasicBlock):
                override(m, cudnn_hacc.resnet_block)
            elif isinstance(m, ConvBNReLU):
                override(m, _conv_relu)
        self.graphs = SmallShapeGraphs(super()._network, pixels=2**20)

    def _network(self, x: torch.Tensor) -> torch.Tensor:
        return self.graphs(x)

    def release_graphs(self) -> None:
        """Release captured CUDA graphs and their activation buffers."""
        self.graphs.release()


class _Head(torch.nn.Module):
    """The main head of a BiSeNet as one module (what the MLX graph exports)."""

    def __init__(self, net: BiSeNet) -> None:
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _main_head(self.net, x)


def _mlx(portable: type[Portable]) -> type[Portable]:
    base = mlx_wrap.port(portable, attrs=())

    class Mlx(base):  # ty: ignore[unsupported-base]
        """Apple MLX: the main head runs through the exported-graph translation."""

        def __init__(self, ctx: Context) -> None:
            """Wrap the head."""
            super().__init__(ctx)
            from fastforks.shared.mlx_graph import MlxModule  # noqa: PLC0415 - MLX only (imports mlx)

            self._head = MlxModule(_Head(self.net), ctx.dtype, kernels=ctx.mode == "kernels")

        def _network(self, x: torch.Tensor) -> torch.Tensor:
            return self._head(x)

    Mlx.__name__ = Mlx.__qualname__ = f"Mlx{portable.__name__}"
    return Mlx


RUNNERS = {
    "portable": Portable,
    "kernels": Kernels,
}
# FASTFORKS_MLX_GRAPH=1 (diagnostics, tools/mlx_core_ab.py): the exported-graph port the hand-written network replaced
GRAPH_RUNNERS = {"portable_mlx": _mlx(Portable), "kernels_mlx": _mlx(Portable)}
