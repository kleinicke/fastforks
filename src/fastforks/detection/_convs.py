"""How a detection family runs its convolutions: plain PyTorch (portable) or cuDNN fused / fp16-accumulate (kernels)."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import ModuleType
    from typing import Protocol

    from torch import nn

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


_ACTS = {None: 0, "relu": 1, "silu": 3}  # fixed: `fvm_conv`'s epilogue codes of a `ConvBn` activation


class Convs:
    """How the convolutions run: portable = PyTorch conv (+ bias, + residual, + ReLU).

    `slices`: the kernels write a conv's output into a channel slice of a wider buffer (`into`, `pair`), so the
    blocks skip their concatenations.
    """

    slices = False
    dw_into = False  # depthwise convs write channel slices (`conv_relu_shift`'s `out`) without a copy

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


def _fvm_ok(c: nn.Conv2d) -> bool:
    """Whether `fvm_conv`'s implicit-GEMM conv runs `c`: dense, undilated, channels in multiples of 8."""
    return c.groups == 1 and c.dilation == (1, 1) and c.in_channels % 8 == 0 and c.out_channels % 8 == 0


def _relu_fvm(c: nn.Conv2d) -> bool:
    """Whether `fvm_conv` beats cuDNN's fused conv + bias + ReLU on `c` (an `_fvm_ok` conv).

    True from 48 output channels and 384 inputs per output (channels x taps). Measured per call on the RTX 5060 Ti over
    the D-FINE-N..X backbone shapes at 800 x 1344 (results/kgap_trt/dfine_relu): the narrower convs run up to 1.18x
    slower on fvm_conv, the wider ones take 0.44-1.0x the time.
    """
    return c.out_channels >= 48 and c.in_channels * c.kernel_size[0] * c.kernel_size[1] >= 384  # noqa: PLR2004


class FusedConvs(Convs):
    """Kernels: dense 8-aligned convs by `fvm_conv` (fused bias / residual / ReLU), the others by cuDNN / `cudnn_hacc`.

    `fvm_conv` accumulates in fp16; the other convs run as cuDNN fused conv + bias + ReLU (+ residual) or as
    `cudnn_hacc` fp16-accumulate convs.

    DETR-R50 800 x 1344 (RTX 5060 Ti): 9.75 -> 7.01 ms against cuDNN's fused calls, which accumulate in fp32 and run
    conv + residual + ReLU as a GEMM plus a separate epilogue pass; RT-DETRv2-S (CUDA graph) 3.43 -> 3.07 ms.
    `dense_fvm = False` keeps the dense convs on cuDNN.
    """

    dense_fvm = True

    @property
    def slices(self) -> bool:
        """Whether the dense convs without ReLU run on `fvm_conv` (which writes channel slices)."""
        return self.dense_fvm

    def _fvm_runs(self, c: nn.Conv2d, act: str | None) -> bool:  # noqa: ARG002 - `DepthwiseConvs` reads it
        """Whether `act(c(x))` runs on `fvm_conv` (as the per-act methods choose)."""
        return self.dense_fvm and _fvm_ok(c)

    def into(self, c: nn.Conv2d, x: torch.Tensor, act: str | None, out: torch.Tensor) -> torch.Tensor:
        """`out.copy_(act(c(x)))`, written in place by `fvm_conv` where it runs `c`."""
        from fastforks._optimize.conv_ops import conv_fused_into  # noqa: PLC0415 - lazy: only on the kernels path

        if not self._fvm_runs(c, act):
            return super().into(c, x, act, out)
        return conv_fused_into(x, c.weight, c.bias, None, _padding(c), c.stride, _ACTS[act], out)

    def pair(self, c1: nn.Conv2d, c2: nn.Conv2d, x: torch.Tensor, act: str | None) -> torch.Tensor:
        """`cat([act(c1(x)), act(c2(x))], 1)` as one `fvm_conv` GEMM (bit-equal: output channels are independent)."""
        b1, b2 = c1.bias, c2.bias
        same = (c1.kernel_size, c1.stride, c1.padding) == (c2.kernel_size, c2.stride, c2.padding)
        if not (same and b1 is not None and b2 is not None and self._fvm_runs(c1, act) and self._fvm_runs(c2, act)):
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
        return self._fvm(x, w, b, None, _padding(c1), c1.stride, _ACTS[act])

    def copy(self, out: torch.Tensor, src: torch.Tensor) -> None:
        """`out.copy_(src)` as int64 words (`out` a channel slice of a channels-last buffer)."""
        from fastforks._optimize.conv_ops import copy_into  # noqa: PLC0415 - lazy: only on the kernels path

        copy_into(out, src)

    def __init__(self, hacc: cudnn_hacc.CudnnHalfConv, device: torch.device) -> None:
        """Use `hacc` for the convs without a ReLU that `fvm_conv` does not run; load `fvm_conv` now.

        A module load inside a CUDA graph capture fails.
        """
        from fastforks._optimize.conv_ops import (  # noqa: PLC0415 - lazy: only on the kernels path
            conv_fused,
        )
        from fastforks.kernels import fvm_conv  # noqa: PLC0415

        fvm_conv.load(device)
        self.hacc = hacc
        self._fvm = conv_fused

    def conv(self, c: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
        """`c(x)`, fp16 accumulation (grouped convolutions run as PyTorch's)."""
        if self.dense_fvm and _fvm_ok(c):
            return self._fvm(x, c.weight, c.bias, None, _padding(c), c.stride, 0)
        if c.groups != 1:
            return super().conv(c, x)
        return self.hacc.conv(x, c.weight, c.bias, _padding(c), c.stride, c.dilation)

    def conv_relu(self, c: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
        """`relu(c(x))`, one call."""
        if self.dense_fvm and _fvm_ok(c):
            return self._fvm(x, c.weight, c.bias, None, _padding(c), c.stride, 1)
        return torch.cudnn_convolution_relu(x, c.weight, c.bias, c.stride, _padding(c), c.dilation, c.groups)

    def conv_silu(self, c: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
        """`silu(c(x))`, one call where `fvm_conv` runs `c` (SiLU of the fp32 epilogue value, then rounded)."""
        if self.dense_fvm and _fvm_ok(c):
            return self._fvm(x, c.weight, c.bias, None, _padding(c), c.stride, 3)
        return super().conv_silu(c, x)

    def conv_add(self, c: nn.Conv2d, x: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
        """`c(x) + res`, one call where `fvm_conv` runs `c`."""
        if self.dense_fvm and _fvm_ok(c):
            return self._fvm(x, c.weight, c.bias, res, _padding(c), c.stride, 0)
        return self.conv(c, x).add_(res)

    def conv_add_relu(self, c: nn.Conv2d, x: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
        """`relu(c(x) + res)`, one call."""
        if self.dense_fvm and _fvm_ok(c):
            return self._fvm(x, c.weight, c.bias, res, _padding(c), c.stride, 1)
        return torch.cudnn_convolution_add_relu(
            x, c.weight, res, 1.0, c.bias, c.stride, _padding(c), c.dilation, c.groups
        )

    def max_pool(self, x: torch.Tensor, k: int, stride: int, pad: int) -> torch.Tensor:
        """`F.max_pool2d(x, k, stride, pad)` as `fvm_conv`'s NHWC fp16 pool (no int64 indices; PyTorch's otherwise).

        DETR-R50 stem (64 x 400 x 667): 0.36 ms for PyTorch's NHWC pool with indices.
        """
        from fastforks._optimize.conv_ops import maxpool  # noqa: PLC0415 - lazy: only on the kernels path

        if not x.is_cuda or x.dtype != torch.float16 or x.shape[1] % 8:
            return super().max_pool(x, k, stride, pad)
        return maxpool(x, (k, k), (stride, stride), (pad, pad))


class DepthwiseConvs(FusedConvs):
    """`FusedConvs` with the depthwise convolutions (channels % 8 == 0) through the fvm_conv kernel.

    cuDNN runs a grouped fp16 convolution with its direct kernel, well behind ours (fp32 accumulation both; D-FINE:
    -8 to -32 % per call). The dense convs without ReLU run on fvm_conv, the dense ReLU convs only where `_relu_fvm`
    holds: all of them on fvm_conv made D-FINE-N 2.10 -> 2.30 ms and RT-DETRv4-S 3.10 -> 3.21 ms (800 x 1344, CUDA
    graph), since cuDNN's fused conv + bias + ReLU wins on the narrow ones.
    """

    dense_fvm = False
    dw: ModuleType | None = None  # the `dw_conv` library where the card lists it (set by the runner): same bits, faster
    dense_fvm_no_relu = True  # dense convs without ReLU (plain, SiLU, + residual) through fvm_conv: one launch each

    @property
    def slices(self) -> bool:
        """Whether the dense convs without ReLU run on `fvm_conv`."""
        return self.dense_fvm or self.dense_fvm_no_relu

    def _fvm_runs(self, c: nn.Conv2d, act: str | None) -> bool:
        return _fvm_ok(c) and (self.dense_fvm or (self.dense_fvm_no_relu and (act != "relu" or _relu_fvm(c))))

    def _dense(self, c: nn.Conv2d, x: torch.Tensor, res: torch.Tensor | None, act: int) -> torch.Tensor | None:
        """`act(c(x) + res)` through fvm_conv when `dense_fvm_no_relu` and `c` qualifies, else None.

        cuDNN runs these as an fp16-accumulate conv, a bias add and the SiLU / residual add (three launches).
        """
        if not (self.dense_fvm_no_relu and _fvm_ok(c)):
            return None
        return self._fvm(x, c.weight, c.bias, res, _padding(c), c.stride, act)

    def conv_add(self, c: nn.Conv2d, x: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
        """`c(x) + res`."""
        y = self._dense(c, x, res, 0)
        return super().conv_add(c, x, res) if y is None else y

    def _dw(
        self, c: nn.Conv2d, x: torch.Tensor, act: int, shift: float | None = None, out: torch.Tensor | None = None
    ) -> torch.Tensor | None:
        """`act(c(x)) [+ shift]` through a kernel (`act`: `conv_ops` code), or None if `c` is no such depthwise conv.

        `shift` and `out` only with `dw`.
        """
        from fastforks._optimize.conv_ops import (  # noqa: PLC0415 - lazy: only on the kernels path
            dwconv,
        )

        if not (c.groups == c.in_channels == c.out_channels and c.groups % 8 == 0 and c.dilation == (1, 1)):
            return None
        w = getattr(c, "w_rsc", None)
        if w is None:  # the weight as the kernel reads it: [R, S, C]
            w = c.weight.detach()[:, 0].permute(1, 2, 0).contiguous()
            c.register_buffer("w_rsc", w, persistent=False)
        if self.dw is not None and self.dw.supported(x, w, c.stride, _padding(c)):
            return self.dw.dwconv(x, w, c.bias, c.stride, _padding(c), act, shift, out)
        if shift is not None or out is not None:
            return None
        return dwconv(x, w, c.bias, c.stride, _padding(c), act)

    @property
    def dw_into(self) -> bool:
        """Whether the depthwise convs run on `dw_conv` (which writes channel slices and adds the shift)."""
        return self.dw is not None

    def conv_relu_shift(
        self, c: nn.Conv2d, x: torch.Tensor, shift: float | None, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """`relu(c(x)) + shift` (a separate fp16 add; None: no add), written into `out` if given; one call on `dw`."""
        y = self._dw(c, x, 1, shift, out) if self.dw is not None else None
        return super().conv_relu_shift(c, x, shift, out) if y is None else y

    def conv(self, c: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
        """`c(x)`."""
        y = self._dw(c, x, 0)
        if y is None:
            y = self._dense(c, x, None, 0)
        return super().conv(c, x) if y is None else y

    def conv_relu(self, c: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
        """`relu(c(x))`."""
        y = self._dw(c, x, 1)
        if y is None and self._fvm_runs(c, "relu"):
            y = self._fvm(x, c.weight, c.bias, None, _padding(c), c.stride, 1)
        return super().conv_relu(c, x) if y is None else y

    def conv_silu(self, c: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
        """`silu(c(x))`."""
        y = self._dw(c, x, 3)
        if y is None:
            y = self._dense(c, x, None, 3)
        return super().conv_silu(c, x) if y is None else y
