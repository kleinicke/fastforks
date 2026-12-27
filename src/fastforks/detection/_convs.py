"""How a detection family runs its convolutions: plain PyTorch (portable) or our fused kernels (kernels)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Protocol

    from torch import nn

    from fastforks._optimize.conv_ops import Deconv
    from fastforks.kernels import cudnn_hacc

    class _ResNetBlock(Protocol):
        conv1: nn.Conv2d
        conv2: nn.Conv2d
        downsample: Sequence[nn.Conv2d] | None


def upsample2x(x: torch.Tensor) -> torch.Tensor:
    """`F.interpolate(x, scale_factor=2.0, mode="nearest")` of `[N, C, H, W]` as one broadcast copy (bit-equal).

    The output keeps a channels-last input's layout. PyTorch's channels-last nearest kernel is ~3x slower than the
    copy (RTX 5060 Ti, fp16, 256 channels: 100 x 168 0.47 -> 0.16 ms, 50 x 84 0.11 -> 0.06 ms).
    """
    n, c, h, w = x.shape
    if not x.is_contiguous() and x.is_contiguous(memory_format=torch.channels_last):
        y = x.permute(0, 2, 3, 1)[:, :, None, :, None].expand(n, h, 2, w, 2, c).reshape(n, 2 * h, 2 * w, c)
        return y.permute(0, 3, 1, 2)
    return F.interpolate(x, scale_factor=2.0, mode="nearest")


def upsample2x_into(x: torch.Tensor, out: torch.Tensor) -> None:
    """`out.copy_(upsample2x(x))` for a channels-last `x` and `out` a channel slice of a channels-last buffer."""
    n, c, h, w = x.shape
    dst = out.permute(0, 2, 3, 1).view(n, h, 2, w, 2, c)
    dst.copy_(x.permute(0, 2, 3, 1)[:, :, None, :, None])


def buffer_cl(n: int, c: int, h: int, w: int, like: torch.Tensor) -> torch.Tensor:
    """An empty channels-last `[n, c, h, w]` tensor of `like`'s dtype and device (a block input built in place)."""
    return torch.empty((n, c, h, w), dtype=like.dtype, device=like.device, memory_format=torch.channels_last)


class Convs:
    """How the convolutions run: portable = PyTorch conv (+ bias, + residual, + ReLU).

    `slices`: the kernels write a conv's output into a channel slice of a wider buffer (`into`, `pair`,
    `conv_relu_shift`), so the blocks skip their concatenations.
    """

    slices = False

    def act_conv(self, c: nn.Conv2d, x: torch.Tensor, act: str | None) -> torch.Tensor:
        """`act(c(x))`, `act` as `ConvBn`'s."""
        if act == "relu":
            return self.conv_relu(c, x)
        return self.conv_silu(c, x) if act == "silu" else self.conv(c, x)

    def into(self, c: nn.Conv2d, x: torch.Tensor, act: str | None, out: torch.Tensor) -> torch.Tensor:
        """`out.copy_(act(c(x)))`; returns `out`."""
        out.copy_(self.act_conv(c, x, act))
        return out

    def pair(self, c1: nn.Conv2d, c2: nn.Conv2d, x: torch.Tensor, act: str | None) -> torch.Tensor:
        """`cat([act(c1(x)), act(c2(x))], 1)`."""
        return torch.cat([self.act_conv(c1, x, act), self.act_conv(c2, x, act)], dim=1)

    def copy(self, out: torch.Tensor, src: torch.Tensor) -> None:
        """`out.copy_(src)`."""
        out.copy_(src)

    def conv(self, c: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
        """`c(x)`."""
        return F.conv2d(x, c.weight, c.bias, c.stride, c.padding, c.dilation, c.groups)

    def conv_relu(self, c: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
        """`relu(c(x))`."""
        return F.relu_(F.conv2d(x, c.weight, c.bias, c.stride, c.padding, c.dilation, c.groups))

    def deconv_relu(self, c: nn.ConvTranspose2d, x: torch.Tensor) -> torch.Tensor:
        """`relu(c(x))`."""
        return F.relu_(c(x))

    def conv_silu(self, c: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
        """`silu(c(x))`."""
        return F.silu(self.conv(c, x))

    def conv_relu_shift(
        self, c: nn.Conv2d, x: torch.Tensor, shift: float | None, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """`relu(c(x)) + shift` (a separate fp16 add; None: no add), written into `out` if given."""
        y = self.conv_relu(c, x)
        if shift is not None:
            y = y.add_(shift)
        if out is None:
            return y
        self.copy(out, y)
        return out

    def conv_add(self, c: nn.Conv2d, x: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
        """`c(x) + res`."""
        return F.conv2d(x, c.weight, c.bias, c.stride, c.padding, c.dilation, c.groups).add_(res)

    def conv_add_relu(self, c: nn.Conv2d, x: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
        """`relu(c(x) + res)`."""
        return F.relu_(F.conv2d(x, c.weight, c.bias, c.stride, c.padding, c.dilation, c.groups).add_(res))

    def max_pool(self, x: torch.Tensor, k: int, stride: int, pad: int) -> torch.Tensor:
        """`F.max_pool2d(x, k, stride, pad)`."""
        return F.max_pool2d(x, k, stride, pad)


def resnet_stage(layer: nn.Sequential, x: torch.Tensor, cv: Convs) -> torch.Tensor:
    """A folded torchvision ResNet stage, with the residual and ReLU on the final convolution."""
    for module in layer:
        block = cast("_ResNetBlock", module)
        y = cv.conv_relu(block.conv1, x)
        last = block.conv2
        if hasattr(block, "conv3"):  # bottleneck, stride on conv2
            y = cv.conv_relu(last, y)
            last = cast("nn.Conv2d", block.conv3)
        residual = x if block.downsample is None else cv.conv(block.downsample[0], x)
        x = cv.conv_add_relu(last, y, residual)
    return x


def _padding(c: nn.Conv2d) -> tuple[int, ...]:
    """`c.padding` (always numeric here: `net.py` builds every conv with integer padding)."""
    if isinstance(c.padding, str):
        msg = f"string padding {c.padding!r}"
        raise TypeError(msg)
    return c.padding


class FusedConvs(Convs):
    """Kernels: dense convs by `cudnn_hacc`, depthwise ones by `dw_conv`; bias, residual and activation in the pass."""

    slices = True

    def __init__(self, hacc: cudnn_hacc.CudnnHalfConv, device: torch.device) -> None:
        """Use `hacc`; load `fvm_conv` now (a module load inside a CUDA graph capture fails)."""
        from fastforks._optimize import conv_ops  # noqa: PLC0415 - lazy: only on the kernels path
        from fastforks.kernels import cudnn_hacc, fvm_conv  # noqa: PLC0415

        fvm_conv.load(device)
        self.hacc, self.ops, self.fuse_depthwise = hacc, conv_ops, cudnn_hacc.fuse_depthwise
        self.codes = {None: 0, "relu": conv_ops.RELU, "silu": conv_ops.SILU}  # of a `ConvBn` activation

    def _conv(  # noqa: PLR0913, PLR0917 - what a kernel takes along
        self,
        c: nn.Conv2d,
        x: torch.Tensor,
        act: int = 0,
        res: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        shift: float = 0.0,
    ) -> torch.Tensor:
        """`act(c(x) (+ res)) + shift` (`act`: a `conv_ops` code); `res`: a dense conv's."""
        put: dict[str, Any] = {"affine": (1.0, shift), "out": out}
        if res is None and self.fuse_depthwise(c):
            taps = cast("torch.Tensor", c._taps)  # noqa: SLF001
            return self.ops.dwconv(x, taps, c.bias, c.stride, _padding(c), act, c.dilation, **put)
        return self.hacc.conv(x, c.weight, c.bias, _padding(c), c.stride, c.dilation, res=res, act=act, **put)

    def act_conv(self, c: nn.Conv2d, x: torch.Tensor, act: str | None) -> torch.Tensor:
        """`act(c(x))`."""
        return self._conv(c, x, self.codes[act])

    def into(self, c: nn.Conv2d, x: torch.Tensor, act: str | None, out: torch.Tensor) -> torch.Tensor:
        """`out.copy_(act(c(x)))`, written in place."""
        return self._conv(c, x, self.codes[act], out=out)

    def pair(self, c1: nn.Conv2d, c2: nn.Conv2d, x: torch.Tensor, act: str | None) -> torch.Tensor:
        """`cat([act(c1(x)), act(c2(x))], 1)` as one conv (bit-equal: output channels are independent)."""
        b1, b2 = c1.bias, c2.bias
        same = (c1.kernel_size, c1.stride, c1.padding, c1.dilation) == (
            c2.kernel_size,
            c2.stride,
            c2.padding,
            c2.dilation,
        )
        if not (same and b1 is not None and b2 is not None and c1.groups == c2.groups == 1):
            return super().pair(c1, c2, x, act)
        w, b = getattr(c1, "w_pair", None), getattr(c1, "b_pair", None)
        if w is None or b is None:  # both weights as one, kept on `c1`; the convs keep views of it (no second copy)
            with torch.inference_mode(False), torch.no_grad():  # positional: dynamo traces it
                w = torch.cat([c1.weight, c2.weight]).contiguous(memory_format=torch.channels_last)
                b = torch.cat([b1, b2])
                k = c1.out_channels
                c1.weight.data, c2.weight.data, b1.data, b2.data = w[:k], w[k:], b[:k], b[k:]
            c1.register_buffer("w_pair", w, persistent=False)
            c1.register_buffer("b_pair", b, persistent=False)
        return self.hacc.conv(x, w, b, _padding(c1), c1.stride, c1.dilation, act=self.codes[act])

    def copy(self, out: torch.Tensor, src: torch.Tensor) -> None:
        """`out.copy_(src)` as int64 words (`out` a channel slice of a channels-last buffer)."""
        self.ops.copy_into(out, src)

    def conv(self, c: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
        """`c(x)`."""
        return self._conv(c, x)

    def conv_relu(self, c: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
        """`relu(c(x))`."""
        return self._conv(c, x, self.ops.RELU)

    def deconv_relu(self, c: nn.ConvTranspose2d, x: torch.Tensor) -> torch.Tensor:
        """`relu(c(x))`, one call; `cudnn_hacc.fuse_deconv` has prepared `c`."""
        return cast("Deconv", c._deconv)(x, c.bias, act=self.ops.RELU)  # noqa: SLF001

    def conv_silu(self, c: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
        """`silu(c(x))`."""
        return self._conv(c, x, self.ops.SILU)

    def conv_relu_shift(
        self, c: nn.Conv2d, x: torch.Tensor, shift: float | None, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """`relu(c(x)) + shift` (None: no add) in one pass, written into `out` if given."""
        return self._conv(c, x, self.ops.RELU, None, out, shift or 0.0)

    def conv_add(self, c: nn.Conv2d, x: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
        """`c(x) + res`."""
        return self._conv(c, x, 0, res)

    def conv_add_relu(self, c: nn.Conv2d, x: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
        """`relu(c(x) + res)`."""
        return self._conv(c, x, self.ops.RELU, res)

    def max_pool(self, x: torch.Tensor, k: int, stride: int, pad: int) -> torch.Tensor:
        """`F.max_pool2d(x, k, stride, pad)` as `fvm_conv`'s NHWC fp16 pool (no int64 indices; PyTorch's otherwise).

        DETR-R50 stem (64 x 400 x 667): 0.36 ms for PyTorch's NHWC pool with indices.
        """
        from fastforks._optimize.conv_ops import maxpool  # noqa: PLC0415 - lazy: only on the kernels path

        if not x.is_cuda or x.dtype != torch.float16 or x.shape[1] % 8:
            return super().max_pool(x, k, stride, pad)
        return maxpool(x, (k, k), (stride, stride), (pad, pad))
