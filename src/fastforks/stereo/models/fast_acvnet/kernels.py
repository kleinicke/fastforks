"""Fast-ACVNet's forward on our kernels: fp16 channels-last, float32 inside of the volume and attention passes.

Every BasicConv is one fused kernel; the maps that upstream concatenates are written side by side where they are made.
The correlation, the attention weights and the final upsampling are one or two passes each (`kernels.acv_volume`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeAlias

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.preprocess import mean_std
from fastforks._optimize.conv_ops import copy_into
from fastforks.kernels import acv_volume, stereo_ops
from fastforks.kernels.cudnn_hacc import first_channels, pad8
from fastforks.shared import cnn_kernels

from .net.fast_acv import Fast_ACVNet
from .net.submodule import BasicConv

if TYPE_CHECKING:
    from collections.abc import Sequence

    from fastforks._core.cards import Io

    from .net.fast_acv_plus import Fast_ACVNet_plus

Patched: TypeAlias = Any  # a module that carries our attributes and a replaced forward
TOP_K = 24  # fixed: attention candidates kept per pixel, as in model.py


def prepare(net: Fast_ACVNet | Fast_ACVNet_plus, io: Io, device: torch.device) -> None:
    """Fuse the float32 `net` for `forward` and cast it to fp16.

    Raises:
        RuntimeError: The module tree has no conv + BatchNorm run to fuse.
    """
    m: Patched = net
    acv_volume.load(device)
    m._stereo_ops = stereo_ops.load(device)  # noqa: SLF001
    cnn_kernels.load(device)
    m._stats = torch.tensor(mean_std(io), device=device)  # noqa: SLF001
    if isinstance(net, Fast_ACVNet):  # float32 copies: the fp16 cast below must not round them
        m._scale = net.gamma.item(), net.beta.item()  # noqa: SLF001
        up = m.hourglass_att.conv1_up_  # 12 channels: zeros up to 16, as the next conv reads them
        up.conv.weight = nn.Parameter(F.pad(up.conv.weight.detach(), (0,) * 7 + (4,)), requires_grad=False)
        up.conv.out_channels, up.bn = 16, _padded_norm(up.bn, 4)
        m._patch = pad8(net.patch.weight.detach().float().view(1, -1, 1, 9))[0, :, 0].contiguous()  # noqa: SLF001
    else:
        scale, shift = cnn_kernels.bn_affine(net.corr_stem.bn, net.corr_stem.conv)
        m._corr_stem = net.corr_stem.conv.weight.detach().float() * scale.view(-1, 1, 1, 1, 1), shift  # noqa: SLF001
    for stem in (net.feature.conv_stem, m.stem_2[0].conv):  # the images come with 8 channels
        stem.weight = nn.Parameter(F.pad(stem.weight.detach(), (0, 0, 0, 0, 0, 5)), requires_grad=False)
    for mod in net.modules():  # BasicConv is conv -> BN -> LeakyReLU(0.01): one fused kernel
        if isinstance(mod, BasicConv) and mod.use_bn:
            fused = cnn_kernels.FusedConvBN(mod.conv, mod.bn, cnn_kernels.ACT["leaky"] if mod.relu else 0)
            mod.fused = fused
            mod.forward = fused.forward  # ty: ignore[invalid-assignment]  # per-instance override
    if not cnn_kernels.prepare_generic(net, device):
        msg = "kernels: no conv + BatchNorm run was fused (the module tree changed)"
        raise RuntimeError(msg)


def _padded_norm(bn: nn.BatchNorm3d, pad: int) -> nn.BatchNorm3d:
    """`bn` with `pad` more channels that stay as they are."""
    out = nn.BatchNorm3d(bn.num_features + pad, bn.eps).to(bn.running_mean).eval()
    state = {
        k: F.pad(v, (0, pad), value=float(k in {"weight", "running_var"})) for k, v in bn.state_dict().items() if v.ndim
    }
    out.load_state_dict(state, strict=False)
    return out


def _joined(like: torch.Tensor, channels: int) -> torch.Tensor:
    size, fmt = (like.shape[0], channels, *like.shape[2:]), cnn_kernels.memory_format(like.dim())
    return torch.empty(size, dtype=like.dtype, device=like.device, memory_format=fmt)


def _into(out: torch.Tensor, m: Patched, x: torch.Tensor) -> None:
    """`out[:] = m(x)` for a BasicConv or a Sequential of fused convs."""
    *head, last = [c for c in m if not isinstance(c, nn.Identity)] if isinstance(m, nn.Sequential) else [m]
    for c in head:
        x = c(x)
    fused = getattr(last, "fused", last)
    cnn_kernels.conv_ep(fused.conv, x, fused.s, fused.t, fused.act, out=out)


def _up(deconv: Patched, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
    """`cat((deconv(x), skip), 1)`."""
    c = deconv.conv.out_channels
    y = _joined(skip, c + skip.shape[1])
    _into(y[:, :c], deconv, x)
    copy_into(y[:, c:], skip)
    return y


def _merge(m: Patched, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
    """`Conv2x.forward`."""
    return m.conv2(_up(m.conv1, x, skip))


def _attend(m: Patched, volume: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
    """`channelAtt.forward`, in place."""
    return acv_volume.gate(volume, pad8(m.im_att(image)))


def _hourglass(x: torch.Tensor, downs: Sequence[tuple], ups: Sequence[tuple]) -> torch.Tensor:
    """The 3-D U-Nets: `downs` (convs, attention, image features), `ups` (deconv, convs, attention, image features)."""
    skips = []
    for convs, att, image in downs:
        x = _attend(att, convs(x), image)
        skips.append(x)
    skips.pop()
    for deconv, convs, att, image in ups:
        x = _attend(att, convs(_up(deconv, x, skips.pop())), image)
    return x


def _features(net: Patched, both: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
    """`model._features` of the images in one batch, with the 1/2 stem of all of them."""
    x4, x8, x16, x32 = net.feature(both)
    up = net.feature_up
    x16 = _merge(up.deconv32_16, x32, x16)
    x8 = _merge(up.deconv16_8, x16, x8)
    x4 = _merge(up.deconv8_4, x8, x4)
    c = x4.shape[1]
    quarter = _joined(x4, 2 * c)
    _into(quarter[:, :c], up.conv4, x4)
    del x4
    stem_2 = net.stem_2(both)
    _into(quarter[:, c:], net.stem_4, stem_2)
    if isinstance(net, Fast_ACVNet):
        c = x8.shape[1]
        eighth = _joined(x8, c + 32)
        copy_into(eighth[:, :c], x8)
        _into(eighth[:, c:], net.stem_8, quarter[:, -48:])
        x8 = eighth
    return [quarter, x8, x16, x32], stem_2


def _candidates(
    net: Patched, feats: list[torch.Tensor], images: list[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    """The `TOP_K` disparities of each 1/4 pixel with the largest attention, and that attention."""
    quarter, eighth = feats[:2]
    im8, im16, im32 = images[1:]
    b, hg = len(im8), net.hourglass_att
    if isinstance(net, Fast_ACVNet):
        corr = pad8(acv_volume.norm_corr(im8, eighth[b:], net.maxdisp // 8, 12))
        corr = acv_volume.gate(corr, pad8(net.corr_feature_att_8.im_att(im8)), net._patch)  # noqa: SLF001
        downs = (hg.conv1, hg.feature_att_16, im16), (hg.conv2, hg.feature_att_32, im32)
        x = _hourglass(first_channels(corr, 12), downs, [(hg.conv2_up, hg.agg, hg.feature_att_up_16, im16)])
        cost, stem = hg.conv_final(hg.conv1_up_(x)), quarter[:, -48:]
        return acv_volume.attention_topk(cost, stem[:b], stem[b:], net.maxdisp // 4, TOP_K, net._scale)  # noqa: SLF001
    match = net.desc(net.conv(quarter))
    corr = acv_volume.norm_corr(match[:b], match[b:], net.maxdisp // 4, 1)
    del match
    corr = acv_volume.corr_stem(corr, *net._corr_stem, pad8(net.corr_feature_att_4.im_att(quarter[:b])))  # noqa: SLF001
    downs = (
        (hg.conv1, hg.feature_att_8, im8),
        (hg.conv2, hg.feature_att_16, im16),
        (hg.conv3, hg.feature_att_32, im32),
    )
    ups = (hg.conv3_up, hg.agg_0, hg.feature_att_up_16, im16), (hg.conv2_up, hg.agg_1, hg.feature_att_up_8, im8)
    return acv_volume.softmax_topk(hg.conv1_up(_hourglass(corr, downs, ups)), TOP_K)


def forward(
    net: Fast_ACVNet | Fast_ACVNet_plus, left: torch.Tensor, right: torch.Tensor, pads: tuple[int, int, int, int]
) -> torch.Tensor:
    """`model.forward` of raw `[0, 1]` images `[B, 3, H, W]`, padded by `pads` (`F.pad` order) with zeros."""
    m: Patched = net
    b = len(left)
    both = stereo_ops.norm_pad_pair(m._stereo_ops, left, right, m._stats, pads=pads, fill="zero")  # noqa: SLF001
    feats, stem = _features(m, both)
    del both
    images = [x[:b] for x in feats]
    ind, att = _candidates(m, feats, images)
    volume = acv_volume.weighted(m.concat_feature(feats[0]), ind, att)
    del att
    volume = _attend(m.concat_feature_att_4, m.concat_stem(volume), images[0])
    hg = m.hourglass
    downs = (hg.conv1, hg.feature_att_8, images[1]), (hg.conv2, hg.feature_att_16, images[2])
    x = _hourglass(volume, downs, [(hg.conv2_up, hg.agg, hg.feature_att_up_8, images[1])])
    del volume
    low = acv_volume.regress_top2(hg.conv1_up(x), ind)
    del x
    x = _merge(m.spx_2, m.spx_4(images[0]), stem[:b])
    return acv_volume.context_up(m.spx(x), low)
