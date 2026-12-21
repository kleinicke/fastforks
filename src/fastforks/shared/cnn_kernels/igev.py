"""Kernels-path blocks of the IGEV-Stereo-derived stereo families (one copy instead of up to seven).

IGEV-Stereo, Selective-IGEV, IGEV++, GREAT-IGEV, MonSter, MonSter++ and MoCha-Stereo patch the same upstream blocks
(BasicConv, BasicConv_IN, the batch-norm ResidualBlock, MultiBasicEncoder, ConvGRU, the motion encoder) and look up
the same geometry volume. The fp16 NHWC forwards of those blocks live here; each family's `kernels/inference.py` keeps
only what differs (its forward, its update block, its STRIP_PIXELS). Moving them here changed no output: the
functions are the families' former copies, the ConvGRU the general one of IGEV-Stereo (MonSter's copy was its batch-1
fused path only, the one MonSter takes).

`prepare_encoder(m, strip_pixels)` sets the per-family stripe size of the context encoder's full-resolution stage.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from fastforks._core.kernels import linear
from fastforks._core.patch import base_type, override
from fastforks.kernels.cutlass_conv import ConvEpiArgs
from fastforks.shared import cnn_kernels
from fastforks.shared.cnn_kernels import ACT, CL, bn_affine, conv_ep, conv_fused, cutlass, epilogue, fuse_ok, fused_cfg

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import ModuleType

TAIL = 3  # cutlass_conv affine act 3: relu(res + relu(conv * s + t))
STRIP_HALO = 16  # full-res rows of receptive field of conv1(7x7) + layer1 + layer2 (14), kept even


# ------------------------------------------------------------------------------------------------ patching
def merge_gru_zr(*grus: nn.Module) -> None:
    """Merged z|r conv weights (`g.convzr`) of ConvGRUs, before the dtype cast; the biases go into the context."""
    for g in grus:
        zr = nn.Conv2d(g.convz.in_channels, 2 * g.convz.out_channels, 3, padding=1, bias=False)
        zr.weight.data = torch.cat([g.convz.weight.data, g.convr.weight.data], 0)
        g.convzr = zr.to(g.convz.weight.device)


def prepare_basic_conv(m: nn.Module) -> None:
    """BasicConv (conv -> BN -> LeakyReLU): BN as the conv epilogue's fp32 affine."""
    if m.use_bn:
        m._s, m._t = bn_affine(m.bn, m.conv)
    override(m, basic_conv_forward)


def prepare_resblock(m: nn.Module) -> None:
    """Batch-norm ResidualBlock: its BNs as conv epilogue affines, the tail fused when the conv allows it."""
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
def basic_conv_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:  # BasicConv: conv -> BN -> LeakyReLU(0.01)
    act = ACT["leaky"] if self.relu else 0
    if self.use_bn:
        return conv_ep(self.conv, x, self._s, self._t, act)
    return conv_ep(self.conv, x, None, None, act)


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
    if getattr(self.conv2, "_fuse", False) and x.shape[0] == 1 and x.is_contiguous(memory_format=CL):
        o = conv_fused(self.conv2, y, self.norm2._s, self.norm2._t, TAIL, res=x)  # relu(x + relu(bn(conv)))
        if o is not None:
            return o
    o = conv_ep(self.conv2, y, self.norm2._s, self.norm2._t, ACT["relu"])
    del y
    return epilogue(o, None, None, ACT["relu"], r=x)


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
    H, W = x.shape[-2:]
    rows = max(64, (self._strip_pixels // W) // 2 * 2)
    if rows + 2 * STRIP_HALO >= H or self.downsample != 2:
        x = stem(self, x)
    else:
        out = None
        for r0 in range(0, H, rows):
            r1 = min(H, r0 + rows)
            a, b = max(0, r0 - STRIP_HALO), min(H, r1 + STRIP_HALO)
            y = stem(self, x[:, :, a:b])
            if out is None:
                out = torch.empty(
                    (y.shape[0], y.shape[1], (H + 1) // 2, y.shape[3]), device=y.device, dtype=y.dtype, memory_format=CL
                )
            t = (r0 - a) // 2
            out[:, :, r0 // 2 : (r1 + 1) // 2] = y[:, :, t : t + (r1 + 1) // 2 - r0 // 2]
            del y
        x = out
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


class GeoLookup:
    """FastGeoEncodingVolume (num_levels 2) as one kernel: fp16 level-0 geometry and correlation volumes only, the
    kernel pools level 1 on the fly. Output [B, 2 * (C + 1) * (2r + 1), H, W] fp16 as an NHWC view."""

    def __init__(self, fmap1: torch.Tensor, fmap2: torch.Tensor, geo_volume: torch.Tensor, radius: int) -> None:
        b, c, d, h, w = geo_volume.shape
        self.shape, self.radius = (b, h, w), radius
        # correlation: [B*H, W1, D] @ [B*H, D, W2] (fp16 in, fp32 accumulate, fp16 out)
        f1 = fmap1.permute(0, 2, 3, 1).reshape(b * h, w, -1)
        f2 = fmap2.permute(0, 2, 1, 3).reshape(b * h, -1, w)
        self.geo = geo_volume.permute(0, 3, 4, 1, 2).reshape(b * h * w, c, d).half().contiguous()
        self.corr = torch.bmm(f1.half(), f2.half()).view(b * h * w, w)

    def __call__(self, disp: torch.Tensor) -> torch.Tensor:
        b, h, w = self.shape
        P, C, D = self.geo.shape
        out = torch.empty((P, 2 * (C + 1) * (2 * self.radius + 1)), device=disp.device, dtype=torch.float16)
        dsp = disp.reshape(-1).float().contiguous()
        cnn_kernels.kernels(disp.device).launch(
            "geo_lookup", *linear(P * 2 * (C + 1)), self.geo, C, D, self.corr, self.corr.shape[1], w, dsp, out, P,
            self.radius,
        )  # fmt: skip
        return out.view(b, h, w, -1).permute(0, 3, 1, 2)


def conv_gru_fast(
    self: nn.Module, h: torch.Tensor, ctx: tuple[torch.Tensor, torch.Tensor], parts: Sequence[Any]
) -> torch.Tensor:
    """ConvGRU with fused gates. ctx = (czr, cq): context + conv biases (prepared once); parts: the x inputs as
    tensors, ("pool2x", src) / ("interp", src) (written straight into the [h | x] conv input: no cat, no temporaries)
    or ("fill", fn, width). Updates h in place. The z|r conv reads [h | x] and writes z and r*h from its epilogue
    into a second buffer [r*h | x]; the q conv updates h in place from its epilogue (v8 layout)."""
    czr, cq = ctx
    b, Hd, hh, ww = h.shape
    k = cnn_kernels.kernels(h.device)
    fz = b == 1 and Hd % 8 == 0
    widths = [p.shape[1] if isinstance(p, torch.Tensor) else p[2] if p[0] == "fill" else p[1].shape[1] for p in parts]
    ctot = Hd + sum(widths)
    hx = torch.empty((b, ctot, hh, ww), device=h.device, dtype=h.dtype, memory_format=CL)
    bufs = [hx, torch.empty_like(hx)] if fz else [hx]
    hx[:, :Hd].copy_(h)
    c0 = Hd
    for p, cw in zip(parts, widths, strict=True):
        if not isinstance(p, torch.Tensor) and p[0] == "fill":  # writes its channels into all buffers itself
            p[1](bufs, c0)
            c0 += cw
            continue
        if isinstance(p, torch.Tensor):
            for buf in bufs:
                buf[:, c0 : c0 + cw].copy_(p)
        else:
            kind, src = p
            if not (b == 1 and src.is_contiguous(memory_format=CL) and cw % 8 == 0):
                raise RuntimeError(f"fused GRU input needs batch 1, channels-last, channels % 8 == 0 (got {cw})")
            n = linear(hh * ww * cw // 8)
            if fz:  # one pass, both buffers
                k.launch(
                    kind + "_into2", *n, src, cw, src.shape[2], src.shape[3], hx.data_ptr() + 2 * c0,
                    bufs[1].data_ptr() + 2 * c0, ctot, hh, ww, cw,
                )  # fmt: skip
            else:
                k.launch(
                    kind + "_into", *n, src, cw, src.shape[2], src.shape[3], hx.data_ptr() + 2 * c0, ctot, hh, ww, cw
                )
        c0 += cw
    P = h.numel() // Hd
    if fz:
        rhx = bufs[1]
        zr = torch.empty((b, 2 * Hd, hh, ww), device=h.device, dtype=h.dtype, memory_format=CL)
        e0 = ConvEpiArgs(0, 0, czr.data_ptr(), 2 * Hd, zr.data_ptr(), 2 * Hd, hx.data_ptr(), ctot, rhx.data_ptr())
        e1 = ConvEpiArgs(1, 0, cq.data_ptr(), Hd, zr.data_ptr(), 2 * Hd, h.data_ptr(), Hd)
        if not (
            cutlass(0, hx, self.convzr.weight, (hh, ww), e0)
            and cutlass(fused_cfg(P), rhx, self.convq.weight, (hh, ww), e1)
        ):
            raise RuntimeError("cutlass_conv: GRU conv geometry not supported")
        return h
    zr = cnn_kernels.conv_raw(self.convzr, hx)
    k.launch("gru_zr", *linear(P * Hd), zr, czr, h, Hd, hx, ctot, P, Hd)  # r*h -> hx[:, :Hd]
    q = cnn_kernels.conv_raw(self.convq, hx)
    k.launch("gru_update", *linear(P * Hd), q, cq, zr, h, Hd, P, Hd)
    return h


def prepare_context(model: nn.Module, inp_list: list[torch.Tensor]) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """inp_list[i] = relu(cnet output) -> per level (czr, cq) with the GRU conv biases added once."""
    out = []
    grus = [model.update_block.gru04, model.update_block.gru08, model.update_block.gru16]
    for i, (x, conv) in enumerate(zip(inp_list, model.context_zqr_convs, strict=False)):
        c = conv_ep(conv, x)  # [B, 3*Hd, h, w]
        Hd = c.shape[1] // 3
        g = grus[i]
        bz, br, bq = g.convz.bias.float(), g.convr.bias.float(), g.convq.bias.float()
        czr = epilogue(c[:, : 2 * Hd].contiguous(memory_format=CL), None, torch.cat([bz, br]).contiguous(), 0)
        cq = epilogue(c[:, 2 * Hd :].contiguous(memory_format=CL), None, bq.contiguous(), 0)
        out.append((czr, cq))
    return out


def motion_encoder_fast(self: nn.Module, disp: torch.Tensor, corr: torch.Tensor) -> torch.Tensor:
    cor = conv_ep(self.convc1, corr, act=ACT["relu"])
    cor = conv_ep(self.convc2, cor, act=ACT["relu"])
    d = conv_ep(self.convd1, disp, act=ACT["relu"])
    d = conv_ep(self.convd2, d, act=ACT["relu"])
    out = conv_ep(self.conv, torch.cat([cor, d], 1), act=ACT["relu"], keep_pad=True)  # 127 outputs padded to 128
    if out.shape[1] == self.conv.out_channels + 1:
        out[:, -1:].copy_(disp)  # == torch.cat([out, disp], 1) without the copy
        return out
    return torch.cat([out[:, : self.conv.out_channels], disp], 1).contiguous(memory_format=CL)


def motion_fill_fused(self: nn.Module, disp: torch.Tensor, corr: torch.Tensor) -> tuple[str, torch.Tensor, int] | None:
    """Fused motion encoder: the motion conv (127 outputs + 1 zero pad) writes from its epilogue into the x slot of
    the GRU's [h | x] and [r*h | x] buffers; disp then overwrites the pad channel. Returns ("fill", fn, 128) for
    conv_gru_fast, or None (geometry unsupported)."""
    enc = self
    _, _, hh, ww = disp.shape
    if not fuse_ok(enc.conv, hh, ww) or enc.conv.weight.shape[0] != 128:
        return None
    cor = conv_ep(enc.convc1, corr, act=ACT["relu"])
    d = conv_ep(enc.convd1, disp, act=ACT["relu"])
    cd = torch.empty((1, 128, hh, ww), device=cor.device, dtype=cor.dtype, memory_format=CL)
    # 64-channel convs stay cuDNN + epilogue (+ copy into the cat buffer): fused into the buffer was 1-4 ms slower
    for m, x, c0 in ((enc.convc2, cor, 0), (enc.convd2, d, 64)):
        cd[:, c0 : c0 + 64].copy_(conv_ep(m, x, act=ACT["relu"]))
    del cor, d

    def fill(bufs: list[torch.Tensor], c0: int) -> None:
        out2 = (bufs[1], c0) if len(bufs) > 1 else None
        if conv_fused(enc.conv, cd, None, enc.conv._bias32, ACT["relu"], out=(bufs[0], c0), out2=out2) is None:
            raise RuntimeError("fused motion conv unsupported")
        for b in bufs:
            b[:, c0 + 127 : c0 + 128].copy_(disp)

    return ("fill", fill, 128)


def update_block_fast(
    self: nn.Module, net: nn.Module, ctx: Sequence[Any], corr: torch.Tensor, disp: torch.Tensor, compute_mask: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """BasicMultiUpdateBlock.forward for 3 GRU levels, inference (net updated in place)."""
    conv_gru_fast(self.gru16, net[2], ctx[2], [("pool2x", net[1])])
    conv_gru_fast(self.gru08, net[1], ctx[1], [("pool2x", net[0]), ("interp", net[2])])
    mf = motion_fill_fused(self.encoder, disp, corr) if net[0].shape[0] == 1 else None
    if mf is None:
        mf = motion_encoder_fast(self.encoder, disp, corr)
    conv_gru_fast(self.gru04, net[0], ctx[0], [mf, ("interp", net[1])])
    d = conv_ep(self.disp_head.conv1, net[0], act=ACT["relu"])
    delta = conv_ep(self.disp_head.conv2, d)
    mask = conv_ep(self.mask_feat_4[0], net[0], act=ACT["relu"]) if compute_mask else None
    return net, mask, delta
