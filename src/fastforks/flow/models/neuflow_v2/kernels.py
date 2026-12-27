"""NeuFlow v2's fp16 pass on our kernels: the same arithmetic, every joined map written in place.

The convolutions with their LeakyReLUs run on the fused conv with exact sums; the cross-attention's LayerNorms (fp32
statistics) write into the next product's rows; the features, the residual sums and the flow stay fp32.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F

from fastforks._core.patch import override
from fastforks._optimize.conv_ops import GELU, RELU, SLOPE, conv_fused, copy_into, linear
from fastforks.flow._raft import kernel_flow_lookup
from fastforks.kernels import cudnn_hacc, flash_hacc, flow_upsample, gmflow, torch_ln
from fastforks.kernels.cudnn_hacc import pad8
from fastforks.shared.bn_fold import bn_scale_shift
from fastforks.shared.cnn_kernels import CL

from .net import CONTEXT, FEATURE, ITER_CONTEXT, ITERS_S16, RADIUS, _match, _split

if TYPE_CHECKING:
    from .net import CNNEncoder, ConvBlock, FeatureAttention, NeuFlow, Refine, UpSample

_WINDOWS = (2 * RADIUS + 1) ** 2


def _leaky(conv: torch.nn.Conv2d, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """`leaky_relu(conv(x), 0.1)` in one pass."""
    run, pad = cudnn_hacc.load(x.device).conv, cast("tuple[int, int]", conv.padding)
    return run(x.half(), conv.weight, conv.bias, pad, conv.stride, act=SLOPE, affine=(0.1, 0.0), exact=True, out=out)


def _block(block: ConvBlock, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    return _leaky(block.conv2, _leaky(block.conv1, x), out)


def _map(like: torch.Tensor, channels: int, h: int, w: int) -> torch.Tensor:
    return torch.empty((len(like), channels, h, w), device=like.device, dtype=torch.float16, memory_format=CL)


def _encode(m: CNNEncoder, *images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`CNNEncoder.forward` of both images."""
    img = torch.cat([F.avg_pool2d(image, 2, 2) for image in images])
    h, w = img.shape[2] // 8, img.shape[3] // 8
    x_8 = _map(img, 3 * FEATURE, 2 * h, 2 * w)
    _block(m.block_8_1, img, x_8[:, : 2 * FEATURE])
    img = F.avg_pool2d(img, 2, 2)
    _block(m.block_8_2, img, x_8[:, 2 * FEATURE :])
    x_8 = _block(m.block_cat_8, x_8)
    joined = _map(img, 2 * FEATURE, h, w)
    _block(m.block_16_1, F.avg_pool2d(img, 2, 2), joined[:, :FEATURE])
    _block(m.block_8_16, x_8, joined[:, FEATURE:])
    x_16 = pad8(_block(m.block_cat_16, joined))  # 190 channels and two free ones
    x_16[:, -2] = (torch.arange(h, device=img.device) - h / 2)[:, None]
    x_16[:, -1] = torch.arange(w, device=img.device) - w / 2
    return x_16, x_8


def _cross(m: FeatureAttention, x: torch.Tensor) -> torch.Tensor:
    """`FeatureAttention.forward`."""
    n, c, h, w = x.shape
    low = x.permute(0, 2, 3, 1).reshape(n, h * w, c)
    tokens, half = low.float(), n // 2
    for layer in cast("list[Any]", list(m.layers)):
        q, k, v = linear(low, *layer.qkv).view(n, 1, h * w, 3, c).unbind(3)
        message = torch.empty_like(low)
        for own, other in ((slice(half), slice(half, n)), (slice(half, n), slice(half))):
            flash_hacc.attention_into(message[own, None], q[own], k[other], v[other], c**-0.5)
        message = linear(message, layer.merge.weight, layer.merge.bias)
        rows = torch_ln.padded_layer_norm(message, (*torch_ln.affine16(layer.norm1), layer.norm1.eps), 2 * c)
        rows[..., c:].view(torch.int64).copy_(low.view(torch.int64))
        update = linear(linear(rows, layer.mlp[0].weight, act=GELU), layer.mlp[2].weight)
        source, tokens, low = tokens, torch.empty_like(tokens), torch.empty_like(low)
        gmflow.add_layer_norm(source, update, layer.norm2, tokens, low)
    scale, shift = cast("Any", m).affine
    return torch.addcmul(shift, tokens, scale, out=low).view(n, h, w, c).permute(0, 3, 1, 2)


def _with_coarse(fine: torch.Tensor, coarse: torch.Tensor) -> torch.Tensor:
    """`cat((fine, coarse at twice its size), 1)`."""
    c, (_, k, h, w) = fine.shape[1], coarse.shape
    out = _map(fine, c + k, 2 * h, 2 * w)
    copy_into(out[:, :c], fine)
    to = out[:, c:].permute(0, 2, 3, 1).view(torch.int64).unflatten(2, (w, 2)).unflatten(1, (h, 2))
    to.copy_(coarse.permute(0, 2, 3, 1).view(torch.int64)[:, :, None, :, None])
    return out


def _refine(m: Refine, features: torch.Tensor, context: torch.Tensor, flow: torch.Tensor, iters: int) -> torch.Tensor:
    """`NeuFlow._refine`; conv 1 reads one buffer: [windows | context | iteration context | flow | radius]."""
    widths = _WINDOWS + -_WINDOWS % 8, CONTEXT, ITER_CONTEXT, 2, 1, 5
    x = _map(flow, sum(widths), *flow.shape[2:]).zero_()
    windows, fixed, state, at, radius, _ = x.split(widths, 1)
    copy_into(fixed, context)
    radius.fill_(RADIUS)
    lookup, last = kernel_flow_lookup(*features.chunk(2)), cast("Any", m.conv3)
    for i in range(iters):
        copy_into(windows, pad8(lookup(flow)))
        at.copy_(flow)
        y = _leaky(m.conv2.conv, _leaky(m.conv1.conv, x))
        for layer in m.conv_layers:
            y = _leaky(cast("Any", layer).conv, y)
        y = conv_fused(y, last.weight, last.bias, None, last.padding, last.stride, 0, exact=True)
        if i + 1 < iters:
            torch.clamp(y[:, :ITER_CONTEXT], -4.0, 4.0, out=state)
        flow = flow + y[:, ITER_CONTEXT : ITER_CONTEXT + 2]
    return flow


def _upsample(m: UpSample, image: ConvBlock, image1: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """`UpSample.forward` times 8; conv 1 reads [features | flow]."""
    x = _map(flow, FEATURE + 8, *flow.shape[2:])
    _block(image, image1, x[:, :FEATURE])
    x[:, FEATURE : FEATURE + 2], x[:, FEATURE + 2 :] = flow, 0
    for conv in (m.conv1, m.conv2):
        x = cudnn_hacc.module_conv(conv, x, act=RELU)
    return flow_upsample.convex(flow, m.conv3(x), m.factor)


def _forward(self: NeuFlow, image1: torch.Tensor, image2: torch.Tensor, iters: int) -> torch.Tensor:
    """`NeuFlow.forward`."""
    coarse, fine = _encode(self.backbone, image1, image2)
    coarse, coarse_context = _split(_cross(self.cross_attn_s16, coarse))
    fine, context = _split(fine)
    flow = _match(*coarse.float().chunk(2), self.attend)
    flow = _refine(self.refine_s16, coarse, coarse_context, flow, ITERS_S16)
    flow = F.interpolate(flow, scale_factor=2, mode="nearest") * 2
    fine = self.merge_s8(_with_coarse(fine, coarse))
    context = self.context_merge_s8(_with_coarse(context, coarse_context))
    del coarse, coarse_context
    flow = _refine(self.refine_s8, fine, context, flow, iters)
    del fine, context
    return _upsample(self.upsample_s8, self.conv_s8, image1, flow)


def _channels(conv: torch.nn.Conv2d, *order: int) -> None:
    """Regroup `conv`'s inputs: the parts of these widths, a negative one that many new channels."""
    parts, at = [], 0
    for width in order:
        w = conv.weight
        parts.append(w[:, at : at + width] if width > 0 else w.new_zeros(len(w), -width, *w.shape[2:]))
        at += max(width, 0)
    conv.weight.data = torch.cat(parts, 1).contiguous(memory_format=CL)


def prepare(net: NeuFlow) -> None:
    """Run the fp16 `net` (its weights in fp16, on the device) on the kernels; in place."""
    for m in (net.refine_s16, net.refine_s8):
        _channels(m.conv1.conv, _WINDOWS, -(-_WINDOWS % 8), CONTEXT + ITER_CONTEXT + 3, -5)
        # [delta flow | iteration context] -> the other way, and six free channels
        for p in (m.conv3.weight, cast("torch.Tensor", m.conv3.bias)):
            p.data = F.pad(p.data.roll(-2, 0), (*[0] * (2 * p.dim() - 1), -p.shape[0] % 8))
        m.conv3.weight.data = m.conv3.weight.data.contiguous(memory_format=CL)
    up = net.upsample_s8.conv1
    up.weight.data = pad8(up.weight.data.roll(-2, 1)).contiguous(memory_format=CL)
    attention, bn = net.cross_attn_s16, net.cross_attn_s16.norm
    affine = bn_scale_shift(bn.weight, bn.bias, cast("Any", bn.running_mean), cast("Any", bn.running_var), bn.eps)
    cast("Any", attention).affine = affine
    for layer in cast("list[Any]", list(attention.layers)):
        projections = layer.q_proj, layer.k_proj, layer.v_proj
        layer.qkv = [torch.cat([getattr(p, name).data for p in projections]) for name in ("weight", "bias")]
        layer.mlp[0].weight.data = layer.mlp[0].weight.data.roll(layer.q_proj.in_features, 1)
    cudnn_hacc.route_convs(net.modules(), exact=True)
    override(net, _forward)
