"""PP-LCNet (timm `lcnet_100`, an `EfficientNet` of depthwise-separable blocks) written in MLX, channels last.

Every `BatchNormAct2d` folds into the convolution it follows (its hard swish stays an elementwise epilogue
`mx.compile` fuses). The squeeze-excite of the last blocks sits between the depthwise and the pointwise convolution; the
head's bias-free 1x1 conv after the global pool is one GEMM. The PaddleOCR classifier's log-softmax (`LogSoftmax`
around the timm network) closes the head, in float32.
"""

# ruff: noqa: ANN401 - timm's architecture-specific layers

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torch import nn

from fastforks._core.mlx import mx
from fastforks.shared.libnet.mlx_cnn import _activation, _chain, _linear, _mean_spatial, _mx
from fastforks.shared.libnet.mlx_cnn import _conv_k as _conv

if TYPE_CHECKING:
    from collections.abc import Callable


def _conv_bn(conv: Any, bn: Any, dtype: mx.Dtype) -> Callable:
    """Conv + folded `BatchNormAct2d`, then its activation."""
    if type(conv) is not nn.Conv2d or isinstance(conv.padding, str) or not isinstance(bn.drop, nn.Identity):
        msg = "PP-LCNet with `same` padding convolutions or norm dropout has no MLX port"
        raise NotImplementedError(msg)
    op = _conv(conv, bn, dtype)
    return op if isinstance(bn.act, nn.Identity) else _chain(op, _activation(bn.act))


def _excite(se: Any, dtype: mx.Dtype) -> Callable:
    gate = _chain(
        _linear(se.conv_reduce, dtype), _activation(se.act1), _linear(se.conv_expand, dtype), _activation(se.gate)
    )
    return lambda x: x * gate(_mean_spatial(x))[:, None, None, :]


def _block(block: Any, dtype: mx.Dtype) -> Callable:
    if not (isinstance(block.aa, nn.Identity) and isinstance(block.drop_path, nn.Identity)):
        msg = "PP-LCNet block with anti-aliasing or drop path has no MLX port"
        raise NotImplementedError(msg)
    ops = [_conv_bn(block.conv_dw, block.bn1, dtype)]
    if not isinstance(block.se, nn.Identity):
        ops.append(_excite(block.se, dtype))
    ops.append(_conv_bn(block.conv_pw, block.bn2, dtype))
    path = _chain(*ops)
    return (lambda x: x + path(x)) if block.has_skip else path


def lcnet(net: Any, dtype: mx.Dtype) -> tuple[Callable, Callable]:
    """`(features, head)` of a timm PP-LCNet: NHWC images -> last map, pooled `[B, C]` -> (log-)probabilities.

    `net`: the timm network, or `LogSoftmax` around it (the head then ends in the float32 log-softmax).
    """
    log = not hasattr(net, "conv_head") and hasattr(net, "net")
    net = net.net if log else net
    if (
        net.global_pool.pool_type != "avg"
        or isinstance(net.conv_head, nn.Identity)
        or not isinstance(net.norm_head, nn.Identity)
    ):
        msg = "PP-LCNet without the average pool, the head conv or with a head norm has no MLX port"
        raise NotImplementedError(msg)
    blocks = [_block(b, dtype) for stage in net.blocks for b in stage]
    features = _chain(_conv_bn(net.conv_stem, net.bn1, dtype), *blocks)
    head_w = _mx(net.conv_head.weight.detach().flatten(1).T, dtype)
    head_b = _mx(net.conv_head.bias.detach(), dtype) if net.conv_head.bias is not None else None
    ops: list[Callable] = [
        (lambda x: x @ head_w) if head_b is None else (lambda x: mx.addmm(head_b, x, head_w)),
        _activation(net.act2),
        _linear(net.classifier, dtype),
    ]
    if log:
        ops.append(lambda x: x.astype(mx.float32) - mx.logsumexp(x.astype(mx.float32), axis=-1, keepdims=True))
    return features, _chain(*ops)
