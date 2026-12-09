"""Kernels inference path for RT-MonSter++ (general: any input size /32, no per-size compilation / tuning).

The portable path (`net/inference.py` `forward_fast`: fp16 weights, fp16 autocast, NHWC) on the shared kernels:
  - the Depth Anything V2 ViT-S as the fp16 DINOv2 of `fastforks.shared.depth_anything_v2` (`use_fast_vit`:
    fp16-accumulate GEMMs, `fastbb` flash attention)
  - every other conv as an fp16-accumulate cuDNN graph (`cudnn_hacc`) or CUTLASS conv with the bias / BatchNorm /
    activation in the epilogue (`cutlass_conv`, `igev`; `fastforks.shared.cnn_kernels.prepare_generic`: conv -> BN -> act
    runs as one kernel). Inputs arrive as autocast would pass them to a conv (fp32 disparity / lookup features are
    cast to fp16; no conv runs in the fp32 regions); `BasicConv` / `BasicConv_IN` run conv -> BatchNorm / InstanceNorm
    -> LeakyReLU(0.01) with the norm and the activation in one epilogue (upstream: a separate LeakyReLU pass)
  - every other ReLU joins the epilogue of the conv / InstanceNorm before it (`Sequential(conv | InstanceNorm, ReLU)`,
    the disparity heads, the motion encoders; exact: ReLU commutes with the fp16 rounding); the motion encoders' convs
    write their channel slices of the concatenated outputs directly (`conv_ep_into`, no `torch.cat`)
  - the ConvGRUs as one z|r conv + the q conv, the gates in two kernels (`gru_zr` / `gru_update`, fp32 gate math);
    the motion encoder and the coarser state's interpolation (`interp_into`) write straight into the GRU input
The disparity states, the lookups, the mono scale / shift fit, the warps and the upsampling stay fp32 as portable.
"""

from collections.abc import Callable, Sequence

import torch
from torch import nn

from fastforks._core.kernels import linear
from fastforks._core.patch import base_type, override
from fastforks.kernels import monster_gwc, stereo_ops
from fastforks.shared import cnn_kernels
from fastforks.shared.cnn_kernels import ACT, conv_ep, conv_ep_into, epilogue
from fastforks.shared.depth_anything_v2 import use_fast_vit

from ..net import submodule, update
from ..net.inference import _flaws, forward_fast, prepare
from ..net.monster import Monster


def _h16(x: torch.Tensor) -> torch.Tensor:
    return x.half().contiguous(memory_format=cnn_kernels.memory_format(x.dim()))


def _conv_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """cnn_kernels conv with autocast's input cast (fp16, channels-last)."""
    return conv_ep(self, _h16(x))


_RELU = ACT["relu"]


def _relu_conv(conv: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return conv_ep(conv, _h16(x), None, None, _RELU)


def _conv_relu_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:  # conv of a Sequential(conv, ReLU)
    return _relu_conv(self, x)


def _in_relu_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:  # InstanceNorm of a Sequential(.., IN, ReLU)
    return cnn_kernels.instance_norm(x.contiguous(memory_format=cnn_kernels.memory_format(x.dim())), self.eps, _RELU)


def _empty(like: torch.Tensor, channels: int) -> torch.Tensor:
    n, _, h, w = like.shape
    return torch.empty((n, channels, h, w), device=like.device, dtype=torch.float16, memory_format=torch.channels_last)


def _cat16(parts: list[torch.Tensor]) -> torch.Tensor:
    """`torch.cat(parts, 1)` as a channels-last fp16 buffer (the parts in any dtype / layout: one copy each)."""
    y = _empty(parts[0], sum(p.shape[1] for p in parts))
    c0 = 0
    for p in parts:
        y[:, c0 : c0 + p.shape[1]].copy_(p)
        c0 += p.shape[1]
    return y


def _relu_into(conv: nn.Module, x: torch.Tensor, dest: torch.Tensor, c0: int) -> None:
    conv_ep_into(conv, _h16(x), dest, c0, act=_RELU)


def _disp_head_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:  # DispHead: conv2(relu(conv1(x)))
    return self.conv2(_relu_conv(self.conv1, x))


def _motion_into(
    self: nn.Module, disp: torch.Tensor, disp_mono: torch.Tensor, corr: torch.Tensor, out: torch.Tensor, c0: int
) -> None:
    """`BasicMotionEncoder` into `out[:, c0 : c0 + 128]`: [relu(conv(cat(cor, disp_, disp_mono_))) 127 | disp]."""
    cd = _empty(disp, 192)  # [cor 64 | disp_ 64 | disp_mono_ 64]
    _relu_into(self.convc2, _relu_conv(self.convc1, corr), cd, 0)
    _relu_into(self.convd2, _relu_conv(self.convd1, disp), cd, 64)
    _relu_into(self.convd2_mono, _relu_conv(self.convd1_mono, disp_mono), cd, 128)
    _relu_into(self.conv, cd, out, c0)
    out[:, c0 + 127 : c0 + 128].copy_(disp)  # after the conv: its padded 128th output channel lands there


def _motion_forward(self: nn.Module, disp: torch.Tensor, disp_mono: torch.Tensor, corr: torch.Tensor) -> torch.Tensor:
    """`BasicMotionEncoder`: [relu(conv(cat(cor, disp_, disp_mono_))), disp], every conv writing its slice."""
    out = _empty(disp, 128)
    _motion_into(self, disp, disp_mono, corr, out, 0)
    return out


def _mix2_branch(convs: list[nn.Module], disp: torch.Tensor, cor: torch.Tensor, out: torch.Tensor, c0: int) -> None:
    """One half of `BasicMotionEncoder_mix2`: [relu(conv(cat(cor, disp_))) 63 | disp] into `out[:, c0 : c0 + 64]`."""
    c1, c2, d1, d2, conv = convs
    cd = _empty(disp, 128)  # [cor 64 | disp_ 64]
    _relu_into(c2, _relu_conv(c1, cor), cd, 0)
    _relu_into(d2, _relu_conv(d1, disp), cd, 64)
    _relu_into(conv, cd, out, c0)
    out[:, c0 + 63 : c0 + 64].copy_(disp)  # after the conv (its padded output channel)


def _motion_mix2_forward(
    self: nn.Module,
    disp: torch.Tensor,
    corr: torch.Tensor,
    flaw_stereo: torch.Tensor,
    disp_mono: torch.Tensor,
    corr_mono: torch.Tensor,
    flaw_mono: torch.Tensor,
) -> torch.Tensor:
    """`BasicMotionEncoder_mix2`: [out 63 | disp | out_mono 63 | disp_mono], the slices written in place."""
    out = _empty(disp, 128)
    _motion_mix2_into(self, (disp, corr, flaw_stereo, disp_mono, corr_mono, flaw_mono), out, 0)
    return out


def _motion_mix2_into(self: nn.Module, args: tuple[torch.Tensor, ...], out: torch.Tensor, c0: int) -> None:
    """`BasicMotionEncoder_mix2(*args)` into `out[:, c0 : c0 + 128]`."""
    disp, corr, flaw_stereo, disp_mono, corr_mono, flaw_mono = args
    s = self
    _mix2_branch([s.convc1, s.convc2, s.convd1, s.convd2, s.conv], disp, _cat16([corr, flaw_stereo]), out, c0)
    mono = [s.convc1_mono, s.convc2_mono, s.convd1_mono, s.convd2_mono, s.conv_mono]
    _mix2_branch(mono, disp_mono, _cat16([corr_mono, flaw_mono]), out, c0 + 64)


def _gru(self: nn.Module, h: torch.Tensor, ctx: Sequence[torch.Tensor], hx: torch.Tensor) -> torch.Tensor:
    """ConvGRU on a filled [h | x] buffer: one z|r conv (`convzr`, biases in its epilogue), the gates as two `igev`
    kernels with fp32 math (upstream: 3 convs + 10 elementwise passes).

    `gru_zr`: z = sigmoid(zr + cz), r * h written over h's slice of `hx` (the q conv's input); `gru_update`:
    h = (1 - z) h + z tanh(q + cq) in place (h: the update block's own channels-last state).
    """
    cz, cr, cq = ctx
    hd = h.shape[1]
    zr = conv_ep(self.convzr, hx)
    czr, cq = _cat16([cz, cr]), cq.contiguous(memory_format=torch.channels_last)
    p = h.numel() // hd
    k = cnn_kernels.kernels(h.device)
    k.launch("gru_zr", *linear(p * hd), zr, czr, h, hd, hx, hx.shape[1], p, hd)
    k.launch("gru_update", *linear(p * hd), conv_ep(self.convq, hx), cq, zr, h, hd, p, hd)
    return h


def _gru_forward(
    self: nn.Module, h: torch.Tensor, cz: torch.Tensor, cr: torch.Tensor, cq: torch.Tensor, *x_list: torch.Tensor
) -> torch.Tensor:
    h = h.contiguous(memory_format=torch.channels_last)
    return _gru(self, h, (cz, cr, cq), _cat16([h, *x_list]))


def _gru_into(
    gru: nn.Module, h: torch.Tensor, ctx: Sequence[torch.Tensor], fill: Callable[[torch.Tensor, int], None]
) -> torch.Tensor:
    """`gru(h, *ctx, *x)` with `fill(hx, c0)` writing x into the [h | x] buffer from channel c0 (no cat, no copy)."""
    h = h.contiguous(memory_format=torch.channels_last)
    hx = _empty(h, gru.convq.in_channels)
    hx[:, : h.shape[1]].copy_(h)
    fill(hx, h.shape[1])
    return _gru(gru, h, ctx, hx)


def _interp_into(src: torch.Tensor, dest: torch.Tensor, c0: int) -> None:
    """`update.interp(src, dest)` (bilinear, align_corners) into `dest[:, c0 : c0 + C]`: `interp_into` (batch 1)."""
    c = src.shape[1]
    if dest.shape[0] != 1 or c % 8:
        dest[:, c0 : c0 + c].copy_(update.interp(src, dest))
        return
    src = _h16(src)
    hd, wd = dest.shape[2:]
    cnn_kernels.kernels(dest.device).launch(
        "interp_into", *linear(hd * wd * c // 8), src, c, src.shape[2], src.shape[3], dest.data_ptr() + 2 * c0,
        dest.shape[1], hd, wd, c,
    )  # fmt: skip


def _update_forward(
    self: nn.Module,
    net: list,
    inp: list,
    corr: torch.Tensor | None = None,
    disp: torch.Tensor | None = None,
    disp_mono: torch.Tensor | None = None,
    iter04: bool = True,
    iter08: bool = True,
    iter16: bool = True,
    update: bool = True,
) -> list | tuple:
    """`BasicMultiUpdateBlock`: the motion encoder and the coarser state's interpolation write into the GRU input."""
    if not iter16 or (iter04 and not iter08):  # upstream updates nothing then
        return base_type(self).forward(self, net, inp, corr, disp, disp_mono, iter04, iter08, iter16, update)
    i = 0 if iter04 else 1 if iter08 else 2
    s = self
    enc, gru, head, mask = (
        (s.encoder4, s.gru04, s.disp_head_4x, s.mask_feat_4),
        (s.encoder8, s.gru08_m, s.disp_head_8x, s.mask_feat_8),
        (s.encoder16, s.gru16_m, s.disp_head_16x, s.mask_feat_16),
    )[i]

    def fill(hx: torch.Tensor, c0: int) -> None:
        _motion_into(enc, disp, disp_mono, corr, hx, c0)
        if i < 2:
            _interp_into(net[i + 1], hx, c0 + 128)

    net[i] = _gru_into(gru, net[i], inp[i], fill)
    if not update:
        return net
    delta = head(net[i])
    return net, mask(net[i]), delta


def _update_mix2_forward(
    self: nn.Module,
    net: list,
    inp: list,
    flaw_stereo: torch.Tensor | None = None,
    disp: torch.Tensor | None = None,
    corr: torch.Tensor | None = None,
    flaw_mono: torch.Tensor | None = None,
    disp_mono: torch.Tensor | None = None,
    corr_mono: torch.Tensor | None = None,
    iter04: bool = True,
    iter08: bool = True,
    iter16: bool = True,
    update: bool = True,
) -> list | tuple:
    """`BasicMultiUpdateBlock_mix2`; the 1/4 GRU's input filled in place as in `_update_forward`."""
    if iter16 or iter08:  # not in the test-mode schedule
        return base_type(self).forward(self, net, inp, flaw_stereo, disp, corr, flaw_mono, disp_mono, corr_mono,
                                       iter04, iter08, iter16, update)  # fmt: skip
    if iter04:
        layers = self.args.n_gru_layers

        def fill(hx: torch.Tensor, c0: int) -> None:
            _motion_mix2_into(self.encoder, (disp, corr, flaw_stereo, disp_mono, corr_mono, flaw_mono), hx, c0)
            if layers > 1:
                _interp_into(net[1], hx, c0 + 128)

        net[0] = _gru_into(self.gru04, net[0], inp[0], fill)
    if not update:
        return net
    delta = self.disp_head(net[0])
    return net, self.mask_feat_4(net[0]), delta


_BLOCK_FORWARDS = {
    update.BasicMultiUpdateBlock: _update_forward,
    update.BasicMultiUpdateBlock_mix2: _update_mix2_forward,
}


def _merge_gru_convs(part: nn.Module) -> None:
    """Give every ConvGRU of `part` its merged z|r conv (before `prepare_generic`, which then routes it); the update
    blocks fill the GRU inputs in place."""
    for g in [m for m in part.modules() if base_type(m) is update.ConvGRU]:
        z, r = g.convz, g.convr
        zr = nn.Conv2d(z.in_channels, 2 * z.out_channels, z.kernel_size, padding=z.padding)
        zr.weight.data = torch.cat([z.weight.data, r.weight.data]).contiguous(memory_format=torch.channels_last)
        zr.bias.data = torch.cat([z.bias.data, r.bias.data])
        g.convzr = zr
        override(g, _gru_forward)
    for b in part.modules():
        if base_type(b) in _BLOCK_FORWARDS:
            override(b, _BLOCK_FORWARDS[base_type(b)])


def _fuse_relus(model: nn.Module) -> int:
    """`Sequential(.., conv | InstanceNorm, ReLU)`: the ReLU joins the kernel before it (its slot becomes Identity)."""
    n = 0
    for seq in model.modules():
        if not isinstance(seq, nn.Sequential):
            continue
        kids = list(seq._modules.items())
        for (_, m), (name, nxt) in zip(kids, kids[1:], strict=False):
            f = getattr(m.forward, "__func__", None)
            if base_type(nxt) is not nn.ReLU or f not in _RELU_FORWARDS:
                continue
            override(m, _RELU_FORWARDS[f])
            seq._modules[name] = nn.Identity()
            n += 1
    return n


def _basic_conv_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:  # BasicConv: conv -> BN -> LeakyReLU(0.01)
    act = ACT["leaky"] if self.relu else 0
    if self.use_bn:
        return conv_ep(self.conv, _h16(x), self.bn._s, self.bn._t, act)
    return conv_ep(self.conv, _h16(x), None, None, act)


def _basic_conv_in_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:  # conv -> InstanceNorm -> LeakyReLU
    act = ACT["leaky"] if self.relu else 0
    y = conv_ep(self.conv, _h16(x))
    if not self.use_in:
        return epilogue(y, None, None, act) if act else y
    return cnn_kernels.instance_norm(y, self.IN.eps, act)


_RELU_FORWARDS = {_conv_forward: _conv_relu_forward, cnn_kernels._instance_norm_forward: _in_relu_forward}
_MODULE_FORWARDS = {
    update.DispHead: _disp_head_forward,
    update.BasicMotionEncoder: _motion_forward,
    update.BasicMotionEncoder_mix2: _motion_mix2_forward,
}


def prepare_part(part: nn.Module, device: torch.device, *, fuse_relu: bool = True, fuse_gru: bool = True) -> int:
    """Route the convs / norms of an fp16 channels-last `part` through the kernels; returns the number of convs.

    `fuse_relu=False` keeps the standalone ReLU passes and the upstream motion encoder / head forwards, `fuse_gru=False`
    the upstream ConvGRU (A/B, tests).
    """
    if fuse_gru:
        _merge_gru_convs(part)
    cnn_kernels.prepare_generic(part, device)
    n = 0
    for m in part.modules():
        if getattr(m.forward, "__func__", None) is cnn_kernels._conv_forward:
            override(m, _conv_forward)  # replaces cnn_kernels's override
            n += 1
    for m in part.modules():
        t = base_type(m)
        if t is submodule.BasicConv:
            override(m, _basic_conv_forward)
        elif t is submodule.BasicConv_IN:
            override(m, _basic_conv_in_forward)
        elif t in _MODULE_FORWARDS and fuse_relu:
            override(m, _MODULE_FORWARDS[t])
    if fuse_relu:
        _fuse_relus(part)
    return n


@torch.no_grad()
def prepare_kernels(model: Monster, device: torch.device) -> Monster:
    """The portable fp16 preparation, the fp16 DINOv2 and the convs on the fp16-accumulate kernels.

    Raises:
        KernelUnavailableError: A kernel library (or cuDNN) cannot be used on `device`.
        RuntimeError: No conv was routed through the kernels (the module tree changed).
    """
    cnn_kernels.load(device)
    stereo_ops.load(device)
    prepare(model, half=True, channels_last=True)
    use_fast_vit(model.mono_encoder)
    n = sum(prepare_part(child, device) for name, child in model.named_children() if name != "mono_encoder")
    if not n or not any(getattr(m, "_hacc", False) for m in model.modules()):
        msg = "RT-MonSter++ kernels: no conv was routed through the fp16-accumulate kernels"
        raise RuntimeError(msg)
    return model


def _flaws_kernels(feat_right: torch.Tensor, feat_left: torch.Tensor, disps: Sequence[torch.Tensor]) -> list:
    """`monster_gwc.warp_sub` per disparity (one pass from the fp16 channels-last maps: no fp32 NCHW copy of the
    right features, no fp32 warp output); the PyTorch path when the layout does not fit."""
    out = [monster_gwc.warp_sub(feat_right, feat_left, d) for d in disps]
    return out if all(o is not None for o in out) else _flaws(feat_right, feat_left, disps)


def forward_kernels(model: Monster, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """The portable test-mode forward; returns the disparity [B, H, W] (fp32)."""
    return forward_fast(
        model, left, right, selective=monster_gwc.volume, upsample=stereo_ops.convex_upsample, flaws=_flaws_kernels
    )[:, 0]
