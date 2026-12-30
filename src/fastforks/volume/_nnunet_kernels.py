"""nnU-Net's blocks on the GPU kernels, for float16 maps on CUDA (installed by `fuse_blocks`).

A 3x3x3 convolution of few channels (`conv_ops.conv_brick`) applies the norm and the activation of the convolution
before it while it reads that one's map, and sums the moments for its own norm on the way out. `Voxels` is a map with
the norm it still needs; for every other reader `settle` applies it in a pass of its own.
"""

from __future__ import annotations

import math
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F

from fastforks._core.patch import base_type, override
from fastforks._optimize.conv_ops import Voxels, brick_scale, conv_brick, fits_brick
from fastforks.kernels import cudnn_hacc, fvm_conv, vol_norm
from fastforks.volume._nnunet import _SLAB_BYTES, _BasicBlock, _ConvNormAct, _Decoder, _Stacked, conv3d

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from torch import nn

__all__ = ["install"]

_CL = torch.channels_last_3d


def _takes(x: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and x.dtype == torch.float16
        and not (torch.is_grad_enabled() or torch.compiler.is_compiling() or torch.jit.is_tracing())
    )


def _is_brick(conv: nn.Conv3d, n: int, size: Sequence[int]) -> bool:
    """Whether `conv_brick` is the fastest for `n` volumes of this `size`."""
    if conv.groups > 1 or max(conv.dilation) > 1:
        return False
    w, padding, stride = conv.weight, conv.padding, conv.stride
    if torch.version.hip:
        plain = (*w.shape[2:], *padding, *stride) == (3, 3, 3, 1, 1, 1, 1, 1, 1)
        return plain and w.shape[0] % 8 == 0 and fvm_conv.fits_winograd((n, w.shape[1], *size), w.shape)
    return fits_brick(w.shape, padding, stride, w.device)  # ty: ignore[invalid-argument-type]


def _brick(
    block: _ConvNormAct, read: Callable[[int, int], Sequence[Voxels]], d: int, over: torch.Tensor | None = None
) -> Voxels:
    """The brick convolution of `block`, `d` planes; `read(a, b)`: sources with the planes `a - 1 .. b + 1`.

    `over`: a map that may be overwritten, the sources' own. If it is large, the convolution runs on slabs of about
    `_SLAB_BYTES` and writes there: a slab's last plane, which the next slab still reads, once that one has run.
    """
    norm = block.norm
    conv = partial(conv_brick, w=block.conv.weight, moments=True, exact=not getattr(block.conv, "half_acc", False))
    depth = 0 if over is None else max(4, _SLAB_BYTES // over[:, :, 0].nbytes // 4 * 4)  # a brick has 4 planes
    if over is None or depth * 4 > d:
        y, moments = conv(read(0, d))
        parts = [cast("torch.Tensor", moments)]
    else:
        y, parts, held = over, [], None
        for a in range(0, d, depth):
            b = min(a + depth, d)
            part, moments = conv(read(a, b), planes=(a, b))
            parts.append(cast("torch.Tensor", moments))
            if held is not None:
                y[:, :, a - 1].copy_(held)
            y[:, :, a : b - 1].copy_(part[:, :, :-1])
            held = part[:, :, -1].clone()
            del part
        y[:, :, d - 1].copy_(cast("torch.Tensor", held))
    return Voxels(y, brick_scale(parts, norm.weight, norm.bias, norm.eps), block.slope)


def _conv(block: _ConvNormAct, v: Voxels, *, over: bool = False) -> Voxels:
    """The convolution of `block` (its bias would vanish in the norm); `over`: `v`'s map may be overwritten."""
    if _is_brick(block.conv, v.x.shape[0], v.x.shape[2:]):
        return _brick(block, lambda *_: [v], v.x.shape[2], v.x if over else None)
    y = conv3d(block.conv, settle(v), None).contiguous(memory_format=_CL)
    norm = block.norm
    return Voxels(y, vol_norm.scales(y, norm.weight, norm.bias, norm.eps), block.slope)


def settle(v: Voxels, residual: torch.Tensor | None = None, slope: float = 1.0) -> torch.Tensor:
    """`v`'s map (in place) with its norm and activation; with a residual `leaky_relu(map + residual, slope)`."""
    if v.scale is None:
        return v.x
    if residual is None or vol_norm.residual_supported(v.x, residual):
        return vol_norm.apply_(v.x, v.scale, v.slope, residual=residual, residual_slope=slope)
    return F.leaky_relu_(vol_norm.apply_(v.x, v.scale, v.slope).add_(residual), slope)


def _stacked(self: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - a `_Stacked` or its one block
    blocks = getattr(self, "convs", (self,))
    if not _takes(x):
        return base_type(self).forward(self, x)
    v = Voxels(x.contiguous(memory_format=_CL))
    for block in blocks:
        v = _conv(block, v)
    return settle(v)


def _basic_block(self: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - a `_BasicBlock`
    if not _takes(x):
        return base_type(self).forward(self, x)
    x = x.contiguous(memory_format=_CL)
    residual = x if self.skip is None else self.skip(x)
    return settle(_conv(self.conv2, _conv(self.conv1, Voxels(x)), over=True), residual, self.slope)


def _upsampled(up: nn.ConvTranspose3d, x: torch.Tensor, a: int, b: int) -> Voxels:
    """`up(x)`, at least the planes `a .. b`, as a 1x1x1 convolution to all voxels of a cell that stay together."""
    s, cells = up.stride, math.prod(up.stride)
    a, b = a // s[0], -(-b // s[0])
    w = up.weight.permute(2, 3, 4, 1, 0).reshape(-1, x.shape[1], 1, 1, 1).contiguous(memory_format=_CL)
    bias = None if up.bias is None else up.bias.repeat(cells)
    y = cudnn_hacc.conv_half_acc(x[:, :, a:b], w, bias, (0, 0, 0), (1, 1, 1))
    return Voxels(y.movedim(1, -1).unflatten(-1, (cells, -1)), up=s, first=a * s[0])


def _joined(up: nn.ConvTranspose3d, x: torch.Tensor, skip: torch.Tensor, a: int, b: int) -> list[Voxels]:
    return [_upsampled(up, x, max(a - 1, 0), min(b + 1, skip.shape[2])), Voxels(skip)]


def _up_stage(  # noqa: PLR0913, PLR0917 - `_Decoder.up_stage`
    self: Any,  # noqa: ANN401 - a `_Decoder`
    up: nn.ConvTranspose3d,
    stage: _Stacked,
    x: torch.Tensor,
    pending: list[torch.Tensor],
    owned: bool,  # noqa: FBT001
) -> torch.Tensor:
    first = cast("_ConvNormAct", stage.convs[0])
    tiles = up.kernel_size == up.stride and not any((*up.padding, *up.output_padding)) and max(up.dilation) == 1
    fits = tiles and up.groups == 1 and {*up.stride} <= {1, 2} and x.shape[1] % 8 == 0
    if not (fits and _takes(x) and _is_brick(first.conv, x.shape[0], pending[-1].shape[2:])):
        return base_type(self).up_stage(self, up, stage, x, pending, owned)
    skip = pending.pop().contiguous(memory_format=_CL)
    v = _brick(first, partial(_joined, up, x, skip), skip.shape[2], skip if owned else None)
    del skip
    for block in stage.convs[1:]:
        v = _conv(cast("_ConvNormAct", block), v)
    return settle(v)


def install(net: torch.nn.Module) -> None:
    """Run the blocks of `net` on the kernels (a map is only taken with channels in multiples of 8)."""
    blocks = [m for m in net.modules() if isinstance(m, _ConvNormAct)]
    if any(m.conv.out_channels % 8 for m in blocks):
        return
    for m in net.modules():
        if isinstance(m, (_ConvNormAct, _Stacked)):
            override(m, _stacked)
        elif isinstance(m, _BasicBlock):
            override(m, _basic_block)
        elif isinstance(m, _Decoder):
            override(m, _up_stage, "up_stage")
