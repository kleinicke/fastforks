"""The update block of RAFT and its descendants (FlowFormer, GMFlow) on the fused convs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from fastforks._core.patch import override
from fastforks._optimize import conv_ops
from fastforks._optimize.conv_ops import RELU
from fastforks.kernels import gru_conv
from fastforks.kernels.cudnn_hacc import pad8
from fastforks.shared.cnn_kernels import CL, conv_ep, prepare_convs

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import nn


class ContextGRU:
    """ConvGRU steps (RAFT's `SepConvGRU`: a 1 x 5, then a 5 x 1 one) with inputs `[h | context | x]`.

    The context stays the same over the iterations, so its part of the convs runs once (`terms`, with their biases) and
    joins the sums of the gates; an iteration's convs read `[h | x]` (z and r) and `[r h | x]` (q).
    """

    def __init__(
        self, steps: Sequence[tuple[torch.Tensor, torch.Tensor, Any]], context: int, device: torch.device
    ) -> None:
        """`steps`: per ConvGRU the filters and biases of z, r and q, stacked, and the padding; `context`: channels."""
        self.lib, self.hidden = gru_conv.load(device), steps[0][0].shape[0] // 3
        self.steps = []
        n, half = self.hidden, {"device": device, "dtype": torch.float16, "memory_format": CL}
        for w, b, padding in steps:
            own = torch.cat([w[:, :n], w[:, n + context :]], 1)
            own = torch.cat([own, own.new_zeros(len(own), -own.shape[1] % 8, *own.shape[2:])], 1)
            zr, q = (part.detach().to(**half) for part in (own[: 2 * n], own[2 * n :]))
            of_context = w[:, n : n + context].detach().contiguous().to(**half)
            self.steps.append((of_context, b.detach().float().to(device), zr, q, padding))

    def terms(self, context: torch.Tensor) -> list[torch.Tensor]:
        """What the context (fp16, channels-last) adds to z, r and q in each step."""
        return [conv_ops.conv_fused(context, w, None, None, p, (1, 1), 0, shift=b) for w, b, _, _, p in self.steps]

    def __call__(self, hx: torch.Tensor, rhx: torch.Tensor, terms: Sequence[torch.Tensor]) -> torch.Tensor:
        """One iteration on `[h | x]` and `[. | x]`: the new state, a view of `hx`, where it replaces h."""
        n = self.hidden
        h, rh = hx[:, :n], rhx[:, :n]
        z = torch.empty(h.shape, device=h.device, dtype=h.dtype, memory_format=CL)
        for (_, _, zr, q, padding), ctx in zip(self.steps, terms, strict=True):
            self.lib.gates(hx, zr, h, z, rh, ctx=ctx[:, : 2 * n], padding=padding)
            self.lib.state(rhx, q, h, z, (h,), ctx=ctx[:, 2 * n :], padding=padding)
        return h


class _Update:
    """What `update_forward` keeps on its block: the GRU, and the running pass's inputs of it."""

    def __init__(self, block: Any) -> None:  # noqa: ANN401 - upstream's module
        enc, gru, steps = block.encoder, block.gru, []
        for i in (1, 2):
            convs = [getattr(gru, f"conv{part}{i}") for part in ("z", "r", "q")]
            w, b = (torch.cat([getattr(c, name) for c in convs]) for name in ("weight", "bias"))
            steps.append((w, b, convs[0].padding))
        self.motion = enc.conv.out_channels + enc.convf1.in_channels
        self.x = self.motion * (2 if hasattr(block, "aggregator") else 1)  # with GMA's global motion features
        context = gru.convz1.in_channels - gru.convz1.out_channels - self.x
        self.gru = ContextGRU(steps, context, enc.convc1.weight.device)
        self.run: Any = None  # the context it belongs to, its terms, `[h | x]`, `[r h | x]` and the state returned last


def prepare_motion(enc: Any) -> None:  # noqa: ANN401 - a `BasicMotionEncoder`
    """Run a `BasicMotionEncoder` on the fused convs (its forward returns fp16).

    The flow `convf1` reads reaches hundreds of pixels, where fp16 steps are 1/8 px: the flow and the filters are each
    the sum of two fp16 numbers, and the four products of these are its input channels.
    """
    enc.convc1.weight.data = pad8(enc.convc1.weight.data)
    for conv in (enc.convc1, enc.convc2, enc.convf2, enc.conv):
        prepare_convs(conv)
    w = enc.convf1.weight.data.float()
    high = w.half()
    low = (w - high).half()
    enc.convf1.weight.data = pad8(torch.cat((high, high, low, low), 1)).contiguous(memory_format=CL)
    enc.convf1.bias.data = enc.convf1.bias.data.float()
    enc.register_buffer("parts", w.new_tensor((0, 1, 0, 1)).view(4, 1, 1, 1), persistent=False)
    override(enc, motion_forward)


def motion_forward(enc: Any, flow: torch.Tensor, corr: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - a prepared encoder
    """The motion features and the flow."""
    out = _half_map(flow, enc.conv.out_channels + flow.shape[1])
    _motion_encoder(enc, flow, corr, out)
    return out


def prepare_update(block: nn.Module) -> None:
    """Run a `BasicUpdateBlock` or `GMAUpdateBlock` (motion encoder, GRU, flow head, mask) on the fused convs."""
    enc, head, mask = (getattr(block, name) for name in ("encoder", "flow_head", "mask"))
    block._update = _Update(block)  # noqa: SLF001 - read by the forward
    prepare_motion(enc)
    for conv in (head.conv1, head.conv2, mask[0], mask[2]):
        prepare_convs(conv)
    del block.gru  # type: ignore[attr-defined] - its weights are in `_update`
    override(block, update_forward)


def update_forward(  # noqa: PLR0913 - upstream's arguments
    block: Any,  # noqa: ANN401 - a prepared module, typed dynamically
    net: torch.Tensor,
    inp: torch.Tensor,
    corr: torch.Tensor,
    flow: torch.Tensor,
    *attention: Any,  # noqa: ANN401 - GMA's
    upsample: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """The new state (fp16), the upsampling mask in the last iteration (`upsample`) and the flow update (both fp32).

    The motion features go straight into the GRU's two inputs, which last over the iterations.
    """
    u = block._update  # noqa: SLF001 - set by `prepare_update`
    n = u.gru.hidden
    if u.run is None or u.run[0] is not inp:
        hx, rhx = (_half_map(net, n + u.x) for _ in range(2))
        u.run = [inp, u.gru.terms(inp.to(torch.float16, memory_format=CL)), hx, rhx, None]
    _, terms, hx, rhx, state = u.run
    if net is not state:  # GMFlow starts every iteration from the first state
        hx[:, :n] = net
    motion = hx[:, n : n + u.motion]
    _motion_encoder(block.encoder, flow, corr, motion, rhx[:, n : n + u.motion])
    if attention:
        features = block.aggregator(*attention, motion)
        for x in (hx, rhx):
            x[:, n + u.motion :] = features
    net = u.run[-1] = u.gru(hx, rhx, terms)
    head, mask = block.flow_head, None
    if upsample:
        mask = conv_ep(block.mask[2], conv_ep(block.mask[0], net, act=RELU)).float()
        u.run = None
    return net, mask, conv_ep(head.conv2, conv_ep(head.conv1, net, act=RELU)).float()


def _half_map(like: torch.Tensor, channels: int) -> torch.Tensor:
    shape = (len(like), channels, *like.shape[2:])
    return torch.empty(shape, device=like.device, dtype=torch.float16, memory_format=CL)


def _motion_encoder(enc: Any, flow: torch.Tensor, corr: torch.Tensor, *outs: torch.Tensor) -> None:  # noqa: ANN401 - a torch module, typed dynamically
    """`BasicMotionEncoder.forward` into one or two buffers."""
    x = _half_map(flow, enc.conv.in_channels)
    conv_ep(enc.convc2, conv_ep(enc.convc1, pad8(corr.half()), act=RELU), act=RELU, out=x)
    first, y = enc.convf1, _half_map(flow, 8)
    # Twice the flow in fp16 and what that leaves out, in one pass
    torch.addcmul(flow[:, None], flow.half()[:, None], enc.parts, value=-1, out=y.unflatten(1, (4, 2)))
    y = conv_ops.conv_fused(
        y, first.weight, None, None, first.padding, first.stride, RELU, shift=first.bias, exact=True
    )
    conv_ep(enc.convf2, y, act=RELU, out=x[:, enc.convc2.out_channels :])
    conv_ep(enc.conv, x, act=RELU, out=outs[0], copy=next(iter(outs[1:]), None))
    for out in outs:
        out[:, enc.conv.out_channels :] = flow
