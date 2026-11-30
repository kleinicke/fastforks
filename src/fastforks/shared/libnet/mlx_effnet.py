"""timm's `EfficientNet` class (PP-LCNet `lcnet_100`, EfficientNet-B0) written in MLX, channels last.

Every `BatchNormAct2d` folds into the convolution it follows (its activation stays an elementwise epilogue
`mx.compile` fuses). Depthwise-separable blocks (`DepthwiseSeparableConv`) and inverted residuals have the
squeeze-excite after the depthwise convolution. EfficientNet's head conv and batch norm run on the map before the
pool; PP-LCNet's bias-free head conv comes after the pool and is one GEMM. The PaddleOCR classifier's
log-softmax (`LogSoftmax` around the timm network) closes the head, in float32. Convolutions
with a static `ZeroPad2d` in front (TensorFlow `same` padding, fixed for one input size) take the pad as `mx.pad`.
"""

# ruff: noqa: ANN401 - timm's architecture-specific layers

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from torch import nn

from fastforks._core.mlx import mx
from fastforks._core.patch import base_type
from fastforks.shared.libnet.mlx_cnn import _activation, _chain, _linear, _mean_spatial, _mx
from fastforks.shared.libnet.mlx_cnn import _conv_k as _conv

if TYPE_CHECKING:
    from collections.abc import Callable


def _conv_bn(conv: Any, bn: Any, dtype: mx.Dtype) -> Callable:
    """Conv + folded `BatchNormAct2d`, then its activation."""
    pad = None
    if isinstance(conv, nn.Sequential) and len(conv) == 2 and isinstance(conv[0], nn.ZeroPad2d):  # noqa: PLR2004
        (left, right, top, bottom), conv = conv[0].padding, conv[1]
        pad = [(0, 0), (top, bottom), (left, right), (0, 0)]
    if base_type(conv) is not nn.Conv2d or isinstance(conv.padding, str) or not isinstance(bn.drop, nn.Identity):
        msg = "EfficientNet with dynamic `same` padding convolutions or norm dropout has no MLX port"
        raise NotImplementedError(msg)
    op = _conv(conv, bn, dtype)
    if pad is not None:
        inner = op
        op = lambda x: inner(mx.pad(x, pad))  # noqa: E731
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
    if hasattr(block, "conv_pwl"):  # InvertedResidual: expand, depthwise, squeeze-excite, project
        ops = [_conv_bn(block.conv_pw, block.bn1, dtype), _conv_bn(block.conv_dw, block.bn2, dtype)]
        project = _conv_bn(block.conv_pwl, block.bn3, dtype)
    else:  # DepthwiseSeparableConv: depthwise, squeeze-excite, pointwise
        ops = [_conv_bn(block.conv_dw, block.bn1, dtype)]
        project = _conv_bn(block.conv_pw, block.bn2, dtype)
    if not isinstance(block.se, nn.Identity):
        ops.append(_excite(block.se, dtype))
    path = _chain(*ops, project)
    return (lambda x: x + path(x)) if block.has_skip else path


def _pooled_conv(conv: Any, dtype: mx.Dtype) -> Callable:
    """A 1x1 conv on the pooled `[B, C]` as one GEMM (with or without bias)."""
    weight = _mx(conv.weight.detach().flatten(1).T, dtype)
    if conv.bias is None:
        return lambda x: x @ weight
    bias = _mx(conv.bias.detach(), dtype)
    return lambda x: mx.addmm(bias, x, weight)


def effnet(net: Any, dtype: mx.Dtype) -> tuple[Callable, Callable]:
    """`(features, head)` of a timm `EfficientNet`: NHWC images -> last map, pooled `[B, C]` -> (log-)probabilities.

    `net`: the timm network, or `LogSoftmax` around it (the head then ends in the float32 log-softmax).
    """
    log = not hasattr(net, "conv_head") and hasattr(net, "net")
    net = net.net if log else net
    if net.global_pool.pool_type != "avg":
        msg = "EfficientNet without the average pool has no MLX port"
        raise NotImplementedError(msg)
    blocks = [_block(b, dtype) for stage in net.blocks for b in stage]
    ops: list[Callable] = [_conv_bn(net.conv_stem, net.bn1, dtype), *blocks]
    if hasattr(net, "bn2"):  # `EfficientNet`: the head conv runs on the map, before the pool
        features = _chain(*ops, _conv_bn(net.conv_head, net.bn2, dtype))
        head: list[Callable] = []
    else:  # `MobileNetV3` (PP-LCNet): pool, the bias-free head conv as one GEMM, then its activation
        if isinstance(net.conv_head, nn.Identity) or not isinstance(net.norm_head, nn.Identity):
            msg = "MobileNetV3 without the head conv or with a head norm has no MLX port"
            raise NotImplementedError(msg)
        features = _chain(*ops)
        head = [_pooled_conv(net.conv_head, dtype), _activation(net.act2)]
    ops = [*head, _linear(net.classifier, dtype)]
    if log:
        ops.append(lambda x: x.astype(mx.float32) - mx.logsumexp(x.astype(mx.float32), axis=-1, keepdims=True))
    return features, _chain(*ops)
