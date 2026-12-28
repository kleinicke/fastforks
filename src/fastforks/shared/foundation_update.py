"""The update loop of FoundationStereo and C-FoundationStereo on kernels, for one pair.

Their `BasicSelectiveMultiUpdateBlock` runs without a concatenation: every conv of a GRU has its gate math in its
epilogue (`gru_conv`) and each step writes straight into its channels of the next conv's input. The context channels of
a GRU's first conv give the same in every iteration, so they are convolved once and added as that conv's residual.

Use: `block = UpdateBlock(net.update_block, device)` while the network is fp32, `block.prepare()` once its convs are
fp16 and channels-last; per pair `loop = UpdateLoop(block, net, inp, att)` and `delta = loop.step(geo, disp)`.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple, TypeAlias

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.kernels import linear
from fastforks._optimize import conv_ops
from fastforks.kernels import cudnn_hacc, fs, gru_conv
from fastforks.kernels.cudnn_hacc import conv_half_acc

Patched: TypeAlias = Any  # upstream's modules: torch types every attribute of an `nn.Module` as `Tensor | Module`
CL = torch.channels_last
RELU = 1
HID = 128  # channels of the hidden states and contexts
MLP_ROWS = 128  # `mlp_gelu_res` reads whole tiles of this many pixels
BAND_BYTES = 192 << 20  # `UpdateLoop.correlation` looks up in row bands above this buffer size (12 MP: 782 MB)


class GeoLookup:
    """The matching costs around each pixel's disparity, from a volume and the all-pairs correlation of the image rows.

    Two pyramid levels, the second averaged on the fly.
    """

    def __init__(self, volume: torch.Tensor, corr: torch.Tensor, radius: int) -> None:
        """`volume` `[N, H, W, D, C]` and `corr` `[N * H, W, W]`: contiguous fp16."""
        self.size, self.radius = volume.shape, radius
        self.volume, self.corr = volume.flatten(0, 1), corr
        channels = 2 * (volume.shape[-1] + 1) * (2 * radius + 1)
        self.channels = channels + -channels % 8
        self.buffer: torch.Tensor | None = None  # the zero channels stay zero
        self.kernels = fs.load(volume.device)

    def __call__(self, disp: torch.Tensor, rows: tuple[int, int] | None = None) -> torch.Tensor:
        """`[N, channels, H, W]` channels-last, zero-padded to a multiple of 8 channels; valid until the next call.

        `rows`: only these of the N * H image rows, as `[1, channels, rows, W]`.
        """
        n, h, w, d, c = self.size
        lo, hi = rows or (0, n * h)
        if self.buffer is None or self.buffer.shape[0] < hi - lo:
            self.buffer = self.volume.new_zeros((hi - lo, w, self.channels))
        out, pixels = self.buffer[: hi - lo], (hi - lo) * w
        at = disp.contiguous().view(n * h, w)[lo:hi]
        args = self.volume[lo:hi], c, d, self.corr[lo:hi], w, w, at, out, pixels, self.radius, self.channels
        self.kernels.launch("geo_lookup_hwd", *linear(pixels * 2 * (c + 1)), *args)
        return out.view(-1 if rows is None else 1, h if rows is None else hi - lo, w, self.channels).permute(0, 3, 1, 2)


class _Gate(NamedTuple):
    """The filters of a `RaftConvGRU`; the biases in fp32."""

    zr: torch.Tensor
    zr_bias: torch.Tensor
    q: torch.Tensor
    q_bias: torch.Tensor


class _Gru:
    """The filters of a `SelectiveConvGRU`: conv0 split into those of the context and of the other channels."""

    def __init__(self, gru: Patched) -> None:
        self.conv0, self.conv1 = gru.conv0[0], gru.conv1[0]
        w = self.conv0.weight.detach()
        self.context, self.rest = (t.contiguous(memory_format=CL) for t in w.split([HID, w.shape[1] - HID], 1))
        self.gates = []
        for g in (gru.small_gru, gru.large_gru):
            zr = torch.cat([g.convz.weight.detach(), g.convr.weight.detach()]).contiguous(memory_format=CL)
            bias = torch.cat([g.convz.bias.detach(), g.convr.bias.detach()]).float()
            self.gates.append(_Gate(zr, bias, g.convq.weight, g.convq.bias.detach().float()))


def _edge(block: Patched) -> tuple[torch.Tensor, ...]:
    """The parameters of an EdgeNeXt block as `conv_ops.dwconv` and `mlp_gelu_res` take them.

    Raises:
        NotImplementedError: The kernels do not implement this block.
    """
    dw, up, down = block.dwconv, block.pwconv1, block.pwconv2
    ok = dw.kernel_size == (7, 7) and up.weight.shape == (4 * HID, HID) and isinstance(block.norm, nn.Identity)
    if not ok or block.act.approximate != "none":
        msg = f"the EdgeNeXt kernels take {HID} channels, a 7x7 conv, no norm and GELU, got {block}"
        raise NotImplementedError(msg)
    gamma = torch.ones_like(down.bias) if block.gamma is None else block.gamma
    ts = up.bias, down.bias * gamma, gamma
    up_bias, down_bias, gamma = (t.detach().float().clone() for t in ts)  # the fp16 cast is in place
    return (
        conv_ops.rsc(dw.weight).half(),
        dw.bias.detach().half(),
        up.weight.detach().half(),
        up_bias,
        down.weight.detach().half(),
        gamma,
        down_bias,
    )


class UpdateBlock:
    """The filters of an update block, packed for the kernels."""

    def __init__(self, block: Patched, device: torch.device) -> None:
        """Pack the EdgeNeXt blocks of the fp32 `block`.

        Raises:
            KernelUnavailableError: A library has no usable binary.
            NotImplementedError: See `_edge`.
        """
        cudnn_hacc.load(device)
        self.block, self.fs, self.gru = block, fs.load(device), gru_conv.load(device)
        self.edges = [_edge(b) for b in block.disp_head.conv[2:4]]

    def prepare(self) -> None:
        """Pack the convs, after the fp16 cast; pads the motion encoder's first one for `GeoLookup`."""
        b, enc = self.block, self.block.encoder
        self.grus = [_Gru(g) for g in (b.gru04, b.gru08, b.gru16)]
        first, last = enc.convc1, enc.conv
        w = first.weight.detach()
        first.weight.data = F.pad(w, (0, 0, 0, 0, 0, -w.shape[1] % 8)).contiguous(memory_format=CL)
        # the last channel: the disparity
        pad = HID - last.weight.shape[0]
        self.motion = F.pad(last.weight.detach(), (0, 0) * 3 + (0, pad)).contiguous(memory_format=CL)
        self.motion_bias = F.pad(last.bias.detach(), (0, pad))


class _Level(NamedTuple):
    """The buffers of one level, `[1, C, H, W]` channels-last fp16."""

    gru: _Gru
    x: torch.Tensor  # conv0's input without the context
    context: torch.Tensor  # conv0 of the context
    xh: torch.Tensor  # [conv0's output | h], conv1's input
    hx: torch.Tensor  # conv1's output, the z and r convs' input
    rhx: torch.Tensor  # [r * h | conv0's output], the q convs' input
    z: torch.Tensor
    small: torch.Tensor  # the small GRU's new state
    h: torch.Tensor  # packed
    att: torch.Tensor


def _conv(m: Patched, x: torch.Tensor, act: int = RELU, out: torch.Tensor | None = None) -> torch.Tensor:
    x = x if x.shape[1] == m.weight.shape[1] else cudnn_hacc.pad8(x)  # a stem that `prepare_convs` padded
    return conv_half_acc(x, m.weight, m.bias, m.padding, m.stride, act=act, out=out)


class UpdateLoop:
    """The states of one pair (3 levels, the finest first)."""

    def __init__(
        self, block: UpdateBlock, net: list[torch.Tensor], inp: list[torch.Tensor], att: list[torch.Tensor]
    ) -> None:
        """The first states, contexts and attention maps `[1, C, H, W]`."""
        self.b = block
        size = [t.shape[2:] for t in net]
        new = net[0].new_empty

        def buffer(hw: tuple[int, ...], c: int, shared: torch.Tensor | None = None) -> torch.Tensor:
            t = new(math.prod(hw) * c, dtype=torch.half) if shared is None else shared[: math.prod(hw) * c]
            return t.view(1, *hw, c).permute(0, 3, 1, 2)

        # conv0's and conv1's output channels; the levels take turns with the buffers of these and the gates
        width = [(g.conv0.weight.shape[0], g.conv1.weight.shape[0]) for g in block.grus]
        most = max(math.prod(hw) * max(x + HID, hx) for hw, (x, hx) in zip(size, width, strict=True))
        hx, rhx = (new(most, dtype=torch.half) for _ in range(2))
        z, small = (new(math.prod(size[0]) * HID, dtype=torch.half) for _ in range(2))
        self.levels: list[_Level] = []
        for g, hw, (cx, chx), state, context, a in zip(block.grus, size, width, net, inp, att, strict=True):
            h = state.half().contiguous(memory_format=CL)
            xh = buffer(hw, cx + HID)
            xh[:, cx:] = h
            conv0 = conv_half_acc(context.half(), g.context, None, g.conv0.padding, g.conv0.stride)
            wide = buffer(hw, chx, hx), buffer(hw, cx + HID, rhx), buffer(hw, HID, z), buffer(hw, HID, small)
            x = buffer(hw, g.rest.shape[1])
            self.levels.append(_Level(g, x, conv0, xh, *wide, h, a.half().contiguous()))
        self.matching = buffer(size[0], block.motion.shape[1])  # [correlation | disparity] features

    @property
    def state(self) -> torch.Tensor:
        """The finest level's hidden state `[1, 128, H, W]`."""
        return self.levels[0].h

    def step(self, geo: GeoLookup, disp: torch.Tensor) -> torch.Tensor:
        """One update of the states at the fp32 `disp` `[1, 1, H, W]`: its change, fp16."""
        self._resize("pool2x_into", 1, 2, 0)
        self._update(2)
        self._resize("pool2x_into", 0, 1, 0)
        self._resize("interp_into", 2, 1, HID)
        self._update(1)
        enc, disp = self.b.block.encoder, disp.contiguous()
        split = enc.convc2.weight.shape[0]
        _conv(enc.convc2, self._correlation(geo, disp), out=self.matching[:, :split])
        _conv(enc.convd2, _conv(enc.convd1, disp.half()), out=self.matching[:, split:])
        at = enc.conv.padding, enc.conv.stride
        put: Any = {"out": self.levels[0].x[:, :HID], "extra": (HID - 1, disp)}
        conv_ops.conv_fused(self.matching, self.b.motion, self.b.motion_bias, None, *at, RELU, **put)
        self._resize("interp_into", 1, 0, HID)
        self._update(0)
        return self._disparity_head()

    def _resize(self, kernel: str, source: int, level: int, channel: int) -> None:
        """A neighbour's state into the 128 channels from `channel` on of a level's input."""
        src, dst = self.levels[source].h, self.levels[level].x
        h, w = dst.shape[2:]
        args = src, HID, *src.shape[2:], dst[:, channel:], None, dst.shape[1], h, w, HID
        self.b.fs.launch(kernel, *linear(h * w * HID // 8), *args)

    def _update(self, level: int) -> None:
        """`SelectiveConvGRU.forward`: h = small(h) * att + large(h) * (1 - att)."""
        v = self.levels[level]
        conv0, cx = v.gru.conv0, v.xh.shape[1] - HID
        h, rh = v.xh[:, cx:], v.rhx[:, :HID]
        put: Any = {"out": v.xh[:, :cx], "copy": v.rhx[:, HID:]}
        conv_ops.conv_fused(v.x, v.gru.rest, conv0.bias, v.context, conv0.padding, conv0.stride, RELU, **put)
        _conv(v.gru.conv1, v.xh, out=v.hx)
        small, large = v.gru.gates
        for g, outs, blend in ((small, (v.small,), None), (large, (h, v.h), (v.small, v.att))):
            self.b.gru.gates(v.hx, g.zr, h, v.z, rh, bias=g.zr_bias)
            self.b.gru.state(v.rhx, g.q, h, v.z, outs, bias=g.q_bias, blend=blend)

    def _correlation(self, geo: GeoLookup, disp: torch.Tensor) -> torch.Tensor:
        """The first conv of the looked up costs."""
        conv, (h, w) = self.b.block.encoder.convc1, disp.shape[2:]
        rows = max(1, BAND_BYTES // (w * geo.channels * 2))
        if rows >= h:
            return _conv(conv, geo(disp))
        out = torch.empty((1, conv.weight.shape[0], h, w), dtype=torch.half, device=disp.device, memory_format=CL)
        for lo in range(0, h, rows):
            hi = min(lo + rows, h)
            _conv(conv, geo(disp, (lo, hi)), out=out[:, :, lo:hi])
        return out

    def _disparity_head(self) -> torch.Tensor:
        """`DispHead.forward`: two EdgeNeXt blocks between two convs."""
        first, last = (self.b.block.disp_head.conv[i] for i in (0, 4))
        x = _conv(first, self.state)
        h, w = x.shape[2:]
        tiles = -(-h * w // MLP_ROWS)
        rows = x.new_empty((tiles * MLP_ROWS, HID))
        for dw, bias, up, up_bias, down, gamma, down_bias in self.b.edges:
            out = rows[: h * w].view(1, h, w, HID).permute(0, 3, 1, 2)
            conv_ops.dwconv(x, dw, bias, padding=(3, 3), out=out)
            y = torch.empty_like(x)
            args = rows, up, up_bias, down, gamma, down_bias, x, y, h * w
            self.b.fs.launch("mlp_gelu_res", (tiles, 1, 1), (128, 1, 1), *args)
            x = y
        return last(x)
