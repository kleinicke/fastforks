"""fp32-accumulating fused convs for `optimize`d CNN graphs whose fp16-accumulate convs miss a precision bound.

`rewrite` swaps the graph's `conv_fused` / `conv_fused_into` calls for `conv`: the `pad_conv` library's
fp32-accumulating tile configurations with the same epilogue (bias, residual, activation on the fp32 sum, one rounding
to fp16). That replaces a cuDNN fp32-accumulate conv + separate bias / activation pass, or keeps the fused path where
fp16 accumulation is not precise enough. Without a `pad_conv` binary `rewrite` changes nothing.
"""

from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING

import torch

from fastforks._core.errors import KernelUnavailableError
from fastforks._optimize import conv_ops, ops
from fastforks.kernels import pad_conv

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

__all__ = ["available", "conv", "rewrite"]

_CL = torch.channels_last


def conv(  # noqa: PLR0913, PLR0917 - `conv_fused`'s signature
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None,
    res: torch.Tensor | None,
    padding: Sequence[int],
    stride: Sequence[int],
    act: int,
    cfg: int = -1,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """`conv_ops.conv_fused` (or `conv_fused_into` with `out`) with fp32 accumulation; channels-last fp16 tensors.

    Channel counts that are not multiples of 8 keep the fp16-accumulate `conv_fused`.
    """
    if x.shape[1] % 8 or w.shape[0] % 8:
        if out is not None:
            return conv_ops.conv_fused_into(x, w, bias, res, padding, stride, act, out)
        return conv_ops.conv_fused(x, w, bias, res, padding, stride, act, cfg)
    x, w = x.contiguous(memory_format=_CL), w.contiguous(memory_format=_CL)
    if res is not None:
        res = res.contiguous(memory_format=_CL)
    y = pad_conv.load(x.device).conv(
        x.permute(0, 2, 3, 1),
        w.permute(0, 2, 3, 1),
        bias,
        padding=(int(padding[0]), int(padding[1])),
        stride=(int(stride[0]), int(stride[1])),
        act=act,
        res=None if res is None else res.permute(0, 2, 3, 1),
        out=None if out is None else out.permute(0, 2, 3, 1),
        precise=True,
    )
    return out if out is not None else y.permute(0, 3, 1, 2)


def _into(  # noqa: PLR0913, PLR0917 - `conv_fused_into`'s signature
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None,
    res: torch.Tensor | None,
    padding: Sequence[int],
    stride: Sequence[int],
    act: int,
    out: torch.Tensor,
) -> torch.Tensor:
    return conv(x, w, bias, res, padding, stride, act, out=out)


@functools.cache
def available(device: torch.device) -> bool:
    """Whether the `pad_conv` binary loads for `device` (once per device; logs why not)."""
    try:
        pad_conv.load(device)
    except KernelUnavailableError as exc:
        logging.getLogger(__name__).info("fp16-accumulate fused convs kept: %s", exc.reason)
        return False
    return True


def rewrite(module: torch.nn.Module, device: torch.device) -> int:
    """Swap the `conv_fused` / `conv_fused_into` calls of every fx graph in `module` for the fp32-accumulating ones.

    Returns the number of swapped calls; 0 (nothing changed) without a `pad_conv` binary for `device`.
    """
    if not available(device):
        return 0
    targets: dict[object, Callable[..., torch.Tensor]] = {ops.conv_fused: conv, ops.conv_fused_into: _into}
    swapped = 0
    for gm in module.modules():
        if not isinstance(gm, torch.fx.GraphModule):
            continue
        for node in gm.graph.nodes:
            if node.op == "call_function" and node.target in targets:
                node.target = targets[node.target]
                swapped += 1
        gm.recompile()
    return swapped
