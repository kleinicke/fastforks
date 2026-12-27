"""The network on our kernels: `MemFlowNet.forward_pair` in float16 channels-last.

The update block's input is one map, whose parts are written where they are computed; the correlation windows are
computed on the fly, and the memory readout, whose attention weights are the same in every iteration, keeps them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F

from fastforks._core.half import half_weights
from fastforks._core.kernels import linear
from fastforks._core.patch import override
from fastforks._optimize import conv_ops
from fastforks._optimize.conv_ops import GELU
from fastforks.flow._raft import coords_grid, kernel_lookup
from fastforks.kernels import cudnn_hacc, dw_conv15, kept_attention, raft_flow
from fastforks.kernels.cudnn_hacc import first_channels, module_conv, pad8
from fastforks.shared.bn_fold import fold_batchnorms
from fastforks.shared.instance_norm import fuse_unimatch_encoder

from .net import DIM, FACTOR, LEVELS, PCBlock, ResidualBlock

if TYPE_CHECKING:
    from .net import MemFlowNet, MotionEncoder

READOUT_BYTES = 1 << 30  # fixed: attention weights kept across the iterations (the rest are fused attention in each)
_CL = torch.channels_last


def prepare(net: MemFlowNet, device: torch.device) -> None:
    """Fit the weights of `net` on its CUDA device to `forward_pair`."""
    for library in (cudnn_hacc, dw_conv15, kept_attention, raft_flow):
        library.load(device)
    fold_batchnorms(net.cnet)
    cudnn_hacc.join_act(net.cnet, act="relu1")
    for m in net.cnet.modules():
        if isinstance(m, ResidualBlock):
            override(m, cudnn_hacc.raft_block)
    fuse_unimatch_encoder(net.fnet)
    for m in net.modules():
        if isinstance(m, PCBlock):
            for conv in m.conv_list:
                prepare_depthwise(cast("torch.nn.Conv2d", conv))
    ub = net.update_block
    half_weights(net)
    ub.aggregator.half()
    cudnn_hacc.pad_weight(ub.encoder.convf1)  # `_motion` takes the flow with its zero channels
    cudnn_hacc.pad_weight(cast("torch.nn.Conv2d", ub.encoder.conv.ffn2[2]))  # the flow goes over its two zero channels
    cudnn_hacc.route_convs(net.modules(), exact=True)


def prepare_depthwise(conv: torch.nn.Conv2d) -> None:
    """The taps of a depthwise conv as `_depthwise` reads them, C padded to a multiple of 8.

    With the residual (centre + 1): `gelu(x + conv(x))` is one pass over the map, its sums in fp32.
    """
    k, pad = conv.kernel_size[0], -conv.in_channels % 8
    taps = conv.weight.detach().float()
    taps[:, :, k // 2, k // 2] += 1
    taps = F.pad(taps, (0, 0) * 3 + (0, pad))
    conv.register_buffer("taps", dw_conv15.order(taps[:, 0]) if k == dw_conv15.TAPS else conv_ops.rsc(taps.half()))
    conv.bias = torch.nn.Parameter(F.pad(cast("torch.Tensor", conv.bias).detach().half(), (0, pad)))
    del conv.weight


def _depthwise(conv: torch.nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    """`gelu(x + conv(x))`."""
    k, c = conv.kernel_size[0], x.shape[1]
    x, taps, bias = pad8(x), conv.get_buffer("taps"), cast("torch.Tensor", conv.bias)
    if k == dw_conv15.TAPS:
        return first_channels(dw_conv15.gelu_conv(x, taps, bias), c)
    return first_channels(conv_ops.dwconv(x, taps, bias, (1, 1), (k // 2, k // 2), GELU), c)


def pcblock(m: PCBlock, x: torch.Tensor, act: int = 0, out: torch.Tensor | None = None) -> torch.Tensor:
    """`act(PCBlock.forward)` (into `out`), each sum and GELU in the pass of the conv before it (channels-last fp16)."""
    conv1, conv2, conv3, conv4 = (cast("torch.nn.Conv2d", c) for c in (m.ffn1[0], m.ffn1[2], m.ffn2[0], m.ffn2[2]))
    x = module_conv(conv2, module_conv(conv1, x, act=GELU), res=x, act=GELU)
    for conv in m.conv_list:
        x = _depthwise(cast("torch.nn.Conv2d", conv), x)
    x = module_conv(m.pw, x, res=x, act=GELU)
    return module_conv(conv4, module_conv(conv3, x, act=GELU), act=act, out=out)


def _motion(enc: MotionEncoder, flow: torch.Tensor, corr: torch.Tensor, out: torch.Tensor) -> None:
    """`MotionEncoder.forward` into `out`; `flow` has six more channels, of zeros."""
    c = cast("torch.nn.Conv2d", enc.convc2.ffn2[2]).out_channels
    x = _map(out, enc.conv.pw.in_channels)
    pcblock(enc.convc2, pcblock(enc.convc1, corr, GELU), out=x[:, :c])
    pcblock(enc.convf2, module_conv(enc.convf1, flow), out=x[:, c:])
    pcblock(enc.conv, x, out=out)
    out[:, DIM - 2 :] = flow[:, :2]


def _map(like: torch.Tensor, channels: int) -> torch.Tensor:
    n, _, h, w = like.shape
    return torch.empty((n, channels, h, w), dtype=torch.float16, device=like.device, memory_format=_CL)


def _tokens(x: torch.Tensor) -> torch.Tensor:
    """A channels-last map, or a channel slice of one, as `[N, h * w, C]`."""
    return x.permute(0, 2, 3, 1).flatten(1, 2)


def forward_pair(net: MemFlowNet, image1: torch.Tensor, image2: torch.Tensor, iters: int) -> torch.Tensor:
    """Flow `[B, 2, H, W]` (float32) from `image1` to `image2` (`[-1, 1]`, H and W multiples of 8)."""
    ub = net.update_block
    hidden, inp = net.cnet(image1).split([DIM, DIM], dim=1)
    joined = _map(hidden, 4 * DIM)
    state, context, motion, readout = joined.split(DIM, 1)
    torch.tanh(hidden, out=state)
    torch.clamp(inp, min=0, out=context)
    q, k = (_tokens(t) for t in net.att.to_qk(context).chunk(2, dim=1))
    f1, f2 = net.fnet(torch.cat([image1, image2])).chunk(2)
    lookup = kernel_lookup(f1, f2, LEVELS)
    b, _, h, w = f1.shape
    del hidden, inp, f1, f2
    scale = net.readout_scale(h * w)
    weights = kept_attention.keep(q, k, scale, READOUT_BYTES)
    rest = q[:, None, weights.rows :].contiguous()  # queries of large images whose weights are not kept
    keys = k[:, None].contiguous() if rest.numel() else k
    del q, k
    coords0 = coords_grid(b, h, w, image1.device)
    coords1 = coords0
    base, out, gamma = _tokens(motion), _tokens(readout), ub.aggregator.gamma
    flow = _map(motion, 8).zero_()
    for _ in range(iters):
        torch.sub(coords1, coords0, out=flow[:, :2])
        _motion(ub.encoder, flow, lookup(coords1), motion)
        v = _tokens(ub.aggregator.to_v(motion))
        kept_attention.readout(weights, v, base, gamma, out)
        if rest.numel():
            more = F.scaled_dot_product_attention(rest, keys, v[:, None], scale=scale)[:, 0]
            out[:, weights.rows :] = base[:, weights.rows :] + gamma * more
        pcblock(ub.gru, joined, out=state)
        coords1 = coords1 + pcblock(ub.flow_head, state)
    return _upsample(coords1, ub.mask(state))


def _upsample(coords: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """`net.upsample` of the flow to `coords`, the mask times 0.25."""
    b, _, h, w = coords.shape
    xy, mask = coords.permute(0, 2, 3, 1).contiguous(), mask.contiguous(memory_format=_CL)
    flow = xy.new_empty((b, 2, FACTOR * h, FACTOR * w))
    for i in range(b):
        grid = linear(flow[i, 0].numel())
        raft_flow.load(coords.device).launch("upsample_convex", *grid, xy[i], mask[i], h, w, flow[i])
    return flow
