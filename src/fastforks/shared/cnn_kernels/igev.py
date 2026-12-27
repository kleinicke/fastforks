"""Kernels-path blocks of the IGEV-Stereo-derived stereo families (one copy instead of up to seven).

IGEV-Stereo, Selective-IGEV, IGEV++, GREAT-IGEV, MonSter, MonSter++ and MoCha-Stereo patch the same upstream blocks
(BasicConv, BasicConv_IN, the batch-norm ResidualBlock, MultiBasicEncoder, ConvGRU, the motion encoder) and look up
the same geometry volume. The fp16 NHWC forwards of those blocks live here; each family's `kernels/inference.py` keeps
only what differs (its forward, its update block, its STRIP_PIXELS). DLNR, AANet, DEFOM-Stereo, LiteAnyStereo and
RT-MonSter++ use the same conv, GRU, motion-encoder and refinement blocks.

`prepare_encoder(m, strip_pixels)` sets the per-family stripe size of the context encoder's full-resolution stage.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from fastforks._core.kernels import linear
from fastforks._core.patch import base_type, override
from fastforks._optimize.conv_ops import conv_fused, copy_into
from fastforks.kernels import gru_conv, igevpp, mocha, stereo_ops
from fastforks.kernels.cudnn_hacc import pad8
from fastforks.shared import cnn_kernels
from fastforks.shared.cnn_kernels import ACT, CL, bn_affine, conv_ep, epilogue
from fastforks.shared.row_strips import row_strips

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from types import ModuleType

STRIP_HALO = 16  # full-res rows of receptive field of conv1(7x7) + layer1 + layer2 (14), kept even


# ------------------------------------------------------------------------------------------------ patching
def merge_gru_zr(*grus: nn.Module) -> None:
    """The z and r convs of ConvGRUs as one (`g.convzr`), before the dtype cast."""
    for g in grus:
        z, r = g.convz, g.convr
        g.convzr = nn.Conv2d(z.in_channels, 2 * z.out_channels, z.kernel_size, padding=z.padding)
        g.convzr.weight.data = torch.cat([z.weight.data, r.weight.data])
        g.convzr.bias.data = torch.cat([z.bias.data, r.bias.data])
        del g.convz, g.convr


def merge_lstm_gates(g: nn.Module, context: nn.Module) -> None:
    """The four gate convs of an LSTM as one (`g.conv4`), before the dtype cast; their biases join its `context` conv's
    (`g._tc`)."""
    convs = (g.conv_it, g.conv_ft, g.conv_c_t, g.conv_ot)
    g.conv4 = nn.Conv2d(g.conv_it.in_channels, 4 * g.conv_it.out_channels, 3, padding=1, bias=False)
    g.conv4.weight.data = torch.cat([c.weight.data for c in convs])
    g._tc = (context.bias.float() + torch.cat([c.bias.float() for c in convs])).contiguous()
    del g.conv_it, g.conv_ft, g.conv_c_t, g.conv_ot


def prepare_basic_conv(m: nn.Module, act: int = ACT["leaky"]) -> None:
    """BasicConv (conv -> BN -> LeakyReLU, or `act`): the BN as the conv epilogue's fp32 affine."""
    m._s, m._t = bn_affine(m.bn, m.conv) if m.use_bn else (None, None)
    m._act = act if m.relu else 0
    override(m, basic_conv_forward)


def prepare_resblock(m: nn.Module) -> None:
    """Batch-norm ResidualBlock: its BNs as conv epilogue affines."""
    m.norm1._s, m.norm1._t = bn_affine(m.norm1, m.conv1)
    m.norm2._s, m.norm2._t = bn_affine(m.norm2, m.conv2)
    if m.downsample is not None:
        m.downsample[1]._s, m.downsample[1]._t = bn_affine(m.downsample[1], m.downsample[0])
    override(m, resblock_forward)


def prepare_encoder(m: nn.Module, strip_pixels: int) -> None:
    """MultiBasicEncoder: fused stem, full-resolution stage in row strips of about `strip_pixels` pixels."""
    m.norm1._s, m.norm1._t = bn_affine(m.norm1, m.conv1)
    m._strip_pixels = strip_pixels
    override(m, encoder_stem_forward)


def patch_blocks(model: nn.Module, submodule: ModuleType, extractor: ModuleType, strip_pixels: int) -> None:
    """Patch the IGEV blocks of `model` for the kernels path: BasicConv / BasicConv_IN of `submodule`, the batch-norm
    ResidualBlock and the MultiBasicEncoder of `extractor` (the vendored `net` modules the family builds from)."""
    prepare_lookup_conv(model.update_block.encoder.convc1)
    for m in model.modules():
        t = base_type(m)
        if t is submodule.BasicConv:
            prepare_basic_conv(m)
        elif t is submodule.BasicConv_IN:
            override(m, basic_conv_in_forward)
        elif t is extractor.ResidualBlock and isinstance(m.norm1, nn.BatchNorm2d):
            prepare_resblock(m)
        elif t is extractor.MultiBasicEncoder:
            prepare_encoder(m, strip_pixels)


# ------------------------------------------------------------------------------------------------ blocks
def basic_conv_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return conv_ep(self.conv, x, self._s, self._t, self._act)


def basic_conv_in_forward(
    self: nn.Module, x: torch.Tensor
) -> torch.Tensor:  # BasicConv_IN: conv -> InstanceNorm -> LeakyReLU(0.01)
    act = ACT["leaky"] if self.relu else 0
    y = conv_ep(self.conv, x)
    if not self.use_in:
        return epilogue(y, None, None, act) if act else y
    return cnn_kernels.instance_norm(y, self.IN.eps, act)


def resblock_forward(
    self: nn.Module, x: torch.Tensor
) -> torch.Tensor:  # batch-norm ResidualBlock (context encoder): relu(x + relu(bn2(conv2(relu(bn1(conv1 x))))))
    y = conv_ep(self.conv1, x, self.norm1._s, self.norm1._t, ACT["relu"])
    if self.downsample is not None:
        x = conv_ep(self.downsample[0], x, self.downsample[1]._s, self.downsample[1]._t, 0)
    return conv_ep(self.conv2, y, self.norm2._s, self.norm2._t, ACT["relu"], r=x, after=True)


def stem(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    x = conv_ep(self.conv1, x, self.norm1._s, self.norm1._t, ACT["relu"])
    x = self.layer1(x)
    return self.layer2(x)


def encoder_stem_forward(
    self: nn.Module, x: torch.Tensor, dual_inp: bool = False, num_layers: int = 3
) -> tuple[torch.Tensor, ...]:
    """MultiBasicEncoder with conv1 + norm1 + relu fused. The full-resolution part (conv1, layer1: 64 channels at
    input resolution, then layer2 to 1/2) runs in row strips with a halo: all ops there are local (eval BatchNorm),
    so the result is the same, but only one strip of full-res activations is alive (Midd-F: 3 x 0.78 GB -> ~0.8 GB)."""
    rows = max(64, (self._strip_pixels // x.shape[3]) // 2 * 2)
    x = row_strips(partial(stem, self), [x], rows, STRIP_HALO, 2) if self.downsample == 2 else stem(self, x)
    x = self.layer3(x)
    outputs04 = [f(x) for f in self.outputs04]
    if num_layers == 1:
        return (outputs04,)
    y = self.layer4(x)
    outputs08 = [f(y) for f in self.outputs08]
    if num_layers == 2:
        return (outputs04, outputs08)
    z = self.layer5(y)
    outputs16 = [f(z) for f in self.outputs16]
    return (outputs04, outputs08, outputs16)


def gwc_volume96(left: torch.Tensor, right: torch.Tensor, maxdisp: int) -> torch.Tensor:
    """The group-wise correlation volume (8 groups) of fp16 96-channel features: `[B, 8, D, H, W]` channels-last-3d."""
    b, c, h, w = left.shape
    left, right = left.contiguous(memory_format=CL), right.contiguous(memory_format=CL)
    out = torch.empty((b, 8, maxdisp, h, w), device=left.device, dtype=left.dtype, memory_format=torch.channels_last_3d)
    dchunk = 32
    n = b * -(-maxdisp // dchunk) * h * w
    igevpp.load(left.device).launch("gwc_volume96", *linear(n), left, c, right, c, out, b, h, w, maxdisp, dchunk)
    return out


class GeoLookup:
    """FastGeoEncodingVolume (2 levels, the second pooled on the fly) as one kernel on fp16 level-0 volumes.

    A call gives fp16 NHWC rows `[geo l0 | corr l0 | geo l1 | corr l1]`, zero-padded to a multiple of 8 channels as the
    weights that read them (`prepare_lookup_conv`). `coarser`: IGEV++'s volumes of longer ranges.
    """

    def __init__(
        self, fmap1: torch.Tensor, fmap2: torch.Tensor, volume: torch.Tensor, radius: int, *coarser: torch.Tensor
    ) -> None:
        b, c, _, h, w = volume.shape
        self.shape, self.radius = (b, h, w), radius
        # correlation: [B*H, W1, D] @ [B*H, D, W2] (fp16 in, fp32 accumulate, fp16 out)
        f1 = fmap1.permute(0, 2, 3, 1).reshape(b * h, w, -1)
        f2 = fmap2.permute(0, 2, 1, 3).reshape(b * h, -1, w)
        rows = (b * h * w, c, -1)
        self.geo = [v.permute(0, 3, 4, 1, 2).reshape(rows).half().contiguous() for v in (volume, *coarser)]
        self.corr = torch.bmm(f1.half(), f2.half()).view(b * h * w, w)

    def __call__(self, disp: torch.Tensor, i: int = 0, out: torch.Tensor | None = None) -> torch.Tensor:
        """The rows of volume `i` at `disp / 2**i` (1 and up: `[geo l0]` only), into the first channels of `out`."""
        (b, h, w), (p, c, d), taps = self.shape, self.geo[i].shape, 2 * self.radius + 1
        levels, corr = (1, 0) if i else (2, 1)
        parts = levels * (c + corr)
        if out is None:
            shape = (b, -(-parts * taps // 8) * 8, h, w)
            out = torch.empty(shape, device=disp.device, dtype=torch.float16, memory_format=CL)
        igevpp.load(disp.device).launch(
            "geo_lookup8", *linear(p * (parts + 1)), self.geo[i], c, d, self.corr, w, w,
            disp.reshape(-1).float().contiguous(), 0.5**i, out, out.shape[1], p, self.radius, levels, corr,
        )  # fmt: skip
        return out


def prepare_lookup_conv(conv: nn.Module) -> None:
    """Zero weights for the zero channels behind `GeoLookup`'s rows."""
    conv.weight.data = pad8(conv.weight.data)


def gru_inputs(h: torch.Tensor, parts: Sequence[Any], copies: int = 2) -> list[torch.Tensor]:
    """The conv inputs [h | parts] of a GRU, channels-last; the second copy takes r*h for h from the gates' epilogue.

    A part is a tensor, ("pool2x" | "interp", src), resampled into its place by a kernel (no temporaries), or
    ("fill", fn, channels), where `fn(buffers, first channel)` writes it.
    """
    n, c0, height, width = h.shape
    k = cnn_kernels.kernels(h.device)
    widths = [p.shape[1] if isinstance(p, torch.Tensor) else p[2] if p[0] == "fill" else p[1].shape[1] for p in parts]
    shape = (n, c0 + sum(widths), height, width)
    bufs = [torch.empty(shape, device=h.device, dtype=h.dtype, memory_format=CL) for _ in range(copies)]
    copy_into(bufs[0][:, :c0], h)
    for p, c in zip(parts, widths, strict=True):
        if isinstance(p, torch.Tensor):
            for b in bufs:
                copy_into(b[:, c0 : c0 + c], p)
        elif p[0] == "fill":
            p[1](bufs, c0)
        else:
            src = p[1].contiguous(memory_format=CL)
            if c0 % 8 or c % 8:
                msg = f"gru_inputs: {c} resampled channels at {c0}: not multiples of 8"
                raise ValueError(msg)
            for i in range(n):
                out = bufs[0][i, c0:], bufs[1][i, c0:] if copies > 1 else None
                size = (*src.shape[2:], *out, shape[1], height, width, c)
                k.launch(f"{p[0]}_into", *linear(height * width * c // 8), src[i], c, *size)
        c0 += c
    return bufs


def gru_step(
    gru: cnn_kernels.Patched,
    h: torch.Tensor,
    ctx: torch.Tensor | None,
    hx: torch.Tensor,
    rhx: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    blend: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """One step of a prepared ConvGRU (`merge_gru_zr`) on `gru_inputs`, `h` updated in place (or `out` written).

    The z|r conv reads `hx` and writes z and, into `rhx`, r*h from its epilogue; so does the q conv the new h. `ctx`:
    the context [cz | cr | cq], if any. `blend = (other, att)`: att * other + (1 - att) * new instead of the new state.
    """
    zr, q, n = gru.convzr, gru.convq, h.shape[1]
    k, z = gru_conv.load(h.device), torch.empty_like(h)
    czr, cq = (None, None) if ctx is None else (ctx[:, : 2 * n], ctx[:, 2 * n :])
    k.gates(hx, zr.weight, h, z, rhx[:, :n], bias=zr._bias32, ctx=czr, padding=zr.padding)
    outs = (h if out is None else out,)
    k.state(rhx, q.weight, h, z, outs, bias=q._bias32, ctx=cq, blend=blend, padding=q.padding)


def conv_gru(gru: nn.Module, h: torch.Tensor, ctx: torch.Tensor, parts: Sequence[Any]) -> None:
    """ConvGRU, `h` updated in place; see `gru_inputs` and `gru_step`."""
    gru_step(gru, h, ctx, *gru_inputs(h, parts))


def lstm_step(
    g: cnn_kernels.Patched, h: torch.Tensor, ctx: torch.Tensor, parts: Sequence[Any], hin: torch.Tensor | None = None
) -> None:
    """One step of an LSTM (`merge_lstm_gates`) whose cell input is `h`, updated in place; `hin`: what its gates read
    for `h`. `ctx`: the context, gate biases included; `parts`: see `gru_inputs`."""
    n, hd, height, width = h.shape
    gates, p = conv_ep(g.conv4, gru_inputs(h if hin is None else hin, parts, copies=1)[0]), n * height * width
    mocha.load(h.device).launch("lstm_gates", *linear(p * hd), gates, ctx, None, h, hd, p, hd)


def gru_init(
    cnet: Sequence[Sequence[torch.Tensor]], convs: Sequence[cnn_kernels.Patched]
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """The GRUs' first states and contexts `[cz | cr | cq]` from the context network's `[state, context]` per level.

    The context convs sum at 1/64 of their scale: MonSter++'s contexts reach 1.6e5, and a sum beyond fp16 is NaN in the
    fused conv. A context beyond fp16 is inf then, which only saturates the gates.
    """
    net = [torch.tanh(x[0]).contiguous(memory_format=CL) for x in cnet]
    ctx = []
    for x, conv in zip(cnet, convs, strict=True):
        scale = torch.full((conv.weight.shape[0],), 64.0, device=x[1].device)
        ctx.append(conv_ep(conv, torch.relu(x[1]).div_(64), scale, conv._bias32))
    return net, ctx


# ------------------------------------------------------------------------------------------------ update block
def motion_part(
    conv: nn.Module, disp: torch.Tensor, *branches: tuple[nn.Module, nn.Module, torch.Tensor]
) -> tuple[str, Any, int]:
    """A motion encoder as a part of `gru_inputs`: `conv` on the outputs of the `branches` (conv 1, conv 2, input).

    Its epilogue writes into the x slots of the GRU's [h | x] and [r*h | x] buffers, with `disp` as the last channel
    (the zero padding of the conv).
    """
    relu, c = ACT["relu"], 0
    shape = (disp.shape[0], conv.in_channels, *disp.shape[2:])
    x = torch.empty(shape, device=disp.device, dtype=torch.float16, memory_format=CL)
    for c1, c2, y in branches:
        conv_ep(c2, conv_ep(c1, y, act=relu), act=relu, out=x[:, c:])
        c += c2.out_channels

    def fill(bufs: Sequence[torch.Tensor], c0: int) -> None:
        out, copy = bufs[0][:, c0:], bufs[1][:, c0:] if len(bufs) > 1 else None
        conv_ep(conv, x, act=relu, out=out, copy=copy, extra=disp)

    return ("fill", fill, conv.weight.shape[0])


def motion_fill(enc: nn.Module, disp: torch.Tensor, corr: torch.Tensor, suffix: str = "") -> tuple[str, Any, int]:
    """`motion_part` of a BasicMotionEncoder (`suffix="_mono"`: of the second half of MonSter's mixed one)."""
    c1, c2, d1, d2, conv = (getattr(enc, name + suffix) for name in ("convc1", "convc2", "convd1", "convd2", "conv"))
    return motion_part(conv, disp, (c1, c2, corr), (d1, d2, disp))


def update_grus(
    grus: Sequence[nn.Module],
    net: Sequence[torch.Tensor],
    ctx: Sequence[Any],
    motion: Sequence[Any],
    step: Callable[..., Any] = conv_gru,
) -> None:
    """One pass over an update block's three recurrent units `grus` (fine to coarse), the states `net` in place.

    Each `step(gru, state, context, parts)` reads the neighbouring states, the finest one also the `motion` parts.
    """
    fine, mid, coarse = grus
    step(coarse, net[2], ctx[2], [("pool2x", net[1])])
    step(mid, net[1], ctx[1], [("pool2x", net[0]), ("interp", net[2])])
    step(fine, net[0], ctx[0], [*motion, ("interp", net[1])])


def disp_head(head: nn.Module, h: torch.Tensor) -> torch.Tensor:
    """`DispHead`: conv2(relu(conv1(h)))."""
    return conv_ep(head.conv2, conv_ep(head.conv1, h, act=ACT["relu"]))


def update_block(
    blk: nn.Module, net: Sequence[torch.Tensor], ctx: Sequence[torch.Tensor], motion: Sequence[Any]
) -> torch.Tensor:
    """`BasicMultiUpdateBlock` with 3 GRU levels: `net` updated in place; returns the disparity delta."""
    update_grus((blk.gru04, blk.gru08, blk.gru16), net, ctx, motion)
    return disp_head(blk.disp_head, net[0])


# ------------------------------------------------------------------------------------------------ refinement
def _with_room(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """`basic_conv_forward` into the second half of the map in which `_conv2x_forward` joins it (`_both`)."""
    conv, geometry = self.conv, zip(x.shape[2:], *(self.conv.__dict__[k] for k in _GEOMETRY), strict=True)
    size = [(n + 2 * p - d * (k - 1) - 1) // s + 1 for n, k, s, p, d in geometry]
    c = conv.out_channels
    both = torch.empty((x.shape[0], 2 * c, *size), device=x.device, dtype=torch.float16, memory_format=CL)
    y: Any = conv_ep(conv, x, self._s, self._t, self._act, out=both[:, c:])
    y._both = both
    return y


_GEOMETRY = "kernel_size", "stride", "padding", "dilation"


def _conv2x_forward(self: nn.Module, x: torch.Tensor, rem: torch.Tensor) -> torch.Tensor:
    """`Conv2x.forward`, `conv2(cat((conv1(x), rem), 1))`: `conv1` writes into the joined map."""
    up, (n, c, h, w) = self.conv1, rem.shape
    both = vars(rem).get("_both")
    if both is None:
        both = torch.empty((n, 2 * c, h, w), device=x.device, dtype=torch.float16, memory_format=CL)
        copy_into(both[:, c:], rem)
    conv_ep(up.conv, x, up._s, up._t, up._act, out=both[:, :c])
    return self.conv2(both)


def prepare_hourglasses(u: nn.Module) -> None:
    """The two hourglasses of `refinement_unet` (GA-Net's), after `prepare_basic_conv`: joined maps without copies.

    A map that the next convolution reads, not a transposed one (it reads packed maps only), is written where the later
    join needs it. Not `deconv1a`'s, the largest: its room would be held while the map before it is still in memory.
    """
    for m in u.modules():
        if getattr(m, "concat", False):  # Conv2x
            override(m, _conv2x_forward)
    start = u.conv_start[-1] if isinstance(u.conv_start, nn.Sequential) else u.conv_start
    joined = (u.conv1b, u.conv2b, u.conv3b)
    for m in (start, u.conv1a, u.conv2a, u.conv3a, *(j.conv2 for j in joined)):
        if hasattr(m, "_act") and hasattr(m, "use_bn"):  # a BasicConv, not a deformable one
            override(m, _with_room)


def prepare_refinement_head(conv1: nn.Sequential, conv2: nn.Sequential) -> None:
    """The first convolutions (of the images, of the disparity) for `refinement_head`, before `fuse_sequentials`.

    The disparity (up to 1000) and its filters keep fp32's precision as pairs of fp16 numbers: the products of both
    high parts, of the low input and of the low filters are three input channels.
    """
    a, b = conv1[0], conv2[0]
    a.weight.data = pad8(a.weight.data)
    w = b.weight.data
    high = w.half().float()
    b.weight.data = pad8(torch.cat((high, high, w - high), 1))
    a.in_channels = b.in_channels = 8


def refinement_head(
    conv1: nn.Module, conv2: nn.Module, left: torch.Tensor, right: torch.Tensor, disp: torch.Tensor, mul: float = 1.0
) -> torch.Tensor:
    """`cat((conv1(cat((warp(right, disp) - left, left), 1)), conv2(disp * mul)), 1)`: fp32 maps in, fp16 out."""
    x = stereo_ops.refine_input(stereo_ops.load(disp.device), left, right, disp, mul)
    n, _, h, w = disp.shape
    widths = [m[0].conv.out_channels for m in (conv1, conv2)]
    out = torch.empty((n, sum(widths), h, w), device=x.device, dtype=torch.float16, memory_format=CL)
    for m, part, to in zip((conv1[0], conv2[0]), x.split(8, 1), out.split(widths, 1), strict=True):
        c = m.conv
        at = {"scale": m.s, "shift": m.t, "exact": m is conv2[0], "out": to}
        conv_fused(part, c.weight, None, None, c.padding, c.stride, m.act, c.dilation, **at)
    return out


def refinement_unet(u: nn.Module, xs: list[torch.Tensor]) -> torch.Tensor:
    """The two hourglasses of the full-resolution refinement networks (`Simple_UNet`) on `xs = [x]`.

    Every map is freed after its last use, `x` too (popped).
    """
    x = rem0 = xs.pop()
    x = rem1 = u.conv1a(x)
    x = rem2 = u.conv2a(x)
    x = rem3 = u.conv3a(x)
    x = rem4 = u.conv4a(x)
    x = rem3 = u.deconv4a(x, rem3)
    x = rem2 = u.deconv3a(x, rem2)
    x = rem1 = u.deconv2a(x, rem1)
    x = rem0 = u.deconv1a(x, rem0)
    x = rem1 = u.conv1b(x, rem1)
    x = rem2 = u.conv2b(x, rem2)
    x = rem3 = u.conv3b(x, rem3)
    x = u.conv4b(x, rem4)
    del rem4
    x = u.deconv4b(x, rem3)
    del rem3
    x = u.deconv3b(x, rem2)
    del rem2
    x = u.deconv2b(x, rem1)
    del rem1
    return u.deconv1b(x, rem0)
