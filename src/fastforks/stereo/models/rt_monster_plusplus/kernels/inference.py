"""Kernels inference path for RT-MonSter++ (general: any input size /32, no per-size compilation / tuning).

The portable path (`net/inference.py` `forward_fast`: fp16 weights, NHWC) on the shared kernels:
  - the Depth Anything V2 ViT-S as the fp16 DINOv2 of `fastforks.shared.depth_anything_v2` (`use_fast_vit`:
    fused GEMMs, flash attention)
  - every other conv with the bias / BatchNorm / activation in its epilogue (`fvm_conv`, else a cuDNN
    graph of `cudnn_hacc` and `igev`; `fastforks.shared.cnn_kernels.prepare_generic`: conv -> BN -> act runs as one
    kernel). fp32 inputs (disparities, lookups) are cast to fp16 as by autocast; no conv runs in the fp32 regions
  - activations behind a conv / InstanceNorm join its epilogue (`fuse_acts`, `BasicConv`, the disparity heads)
  - the ConvGRUs as one z|r conv + the q conv with the gate math in their epilogues (`gru_conv`); the motion encoders
    and the coarser state's interpolation write straight into the GRU inputs
  - the padded and normalised inputs, the local volumes, the lookups (the correlations are computed at the looked-up
    pixels only: no all-pairs volume) and the warped feature errors as one kernel each (`monster_gwc`), written into
    the rooms of the convs that read them
The disparity states, the mono scale / shift fit and the sums of every kernel stay fp32 as portable.
"""

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.patch import base_type, override
from fastforks._optimize.conv_ops import copy_into
from fastforks.kernels import dpt_fused, igevpp, monster_gwc, stereo_ops, torch_ln
from fastforks.kernels.cudnn_hacc import pad8
from fastforks.shared import cnn_kernels
from fastforks.shared.cnn_kernels import conv_ep
from fastforks.shared.cnn_kernels.igev import (
    basic_conv_in_forward,
    conv2x_forward,
    conv_gru,
    disp_head,
    gwc_volume96,
    merge_gru_zr,
    motion_fill,
    motion_part,
    prepare_basic_conv,
    prepare_lookup_conv,
)
from fastforks.shared.depth_anything_v2 import use_fast_vit
from fastforks.shared.monster_fit import fit

from ..net import submodule, update
from ..net.inference import prepare
from ..net.monster import Monster


def _join(
    conv: nn.Module, x: torch.Tensor, other: torch.Tensor, res: torch.Tensor | None = None, *, last: bool = False
) -> torch.Tensor:
    """`cat((conv(x) + res, other), 1)` or, with `last`, `cat((other, conv(x)), 1)`: the conv writes into its place."""
    n, c, h, w = other.shape
    shape = n, c + conv.out_channels, h, w
    out = torch.empty(shape, device=x.device, dtype=torch.float16, memory_format=torch.channels_last)
    mine, rest = (out[:, c:], out[:, :c]) if last else (out[:, : conv.out_channels], out[:, conv.out_channels :])
    copy_into(rest, other)
    conv_ep(conv, x, r=res, out=mine)
    return out


def _joined_features(t: nn.Module, features: list[torch.Tensor], stems: list[torch.Tensor]) -> list[torch.Tensor]:
    """`Feat_transfer`'s maps, each beside its stem's: 1/16, 1/8, 1/4."""
    f4, f8, f16 = features
    y16 = conv_ep(t.res_16x, f16, r=t.conv16x(f16))
    y8 = conv_ep(t.res_8x, f8, r=t.conv8x(_join(t.conv_up_16x, y16, f8, last=True)))
    y4 = _join(t.res_4x, f4, stems[2], t.conv4x(_join(t.conv_up_8x, y8, f4, last=True)))
    return [torch.cat((y16, stems[0]), 1), torch.cat((y8, stems[1]), 1), y4]


def _update_forward(
    self: nn.Module,
    net: list,
    inp: list,
    corr: torch.Tensor,
    disp: torch.Tensor,
    disp_mono: torch.Tensor,
    iter04: bool = True,
    iter08: bool = True,
    iter16: bool = True,
) -> tuple[list, torch.Tensor, torch.Tensor]:
    """`BasicMultiUpdateBlock`: one scale's GRU, the motion encoder and the coarser state written into its input."""
    i = 0 if iter04 else 1 if iter08 else 2
    enc, gru, head, mask = (
        (self.encoder4, self.gru04, self.disp_head_4x, self.mask_feat_4),
        (self.encoder8, self.gru08_m, self.disp_head_8x, self.mask_feat_8),
        (self.encoder16, self.gru16_m, self.disp_head_16x, self.mask_feat_16),
    )[i]
    c, d, m = (
        (enc.convc1, enc.convc2, corr),
        (enc.convd1, enc.convd2, disp),
        (enc.convd1_mono, enc.convd2_mono, disp_mono),
    )
    coarser = [("interp", net[i + 1])] if i < 2 else []
    conv_gru(gru, net[i], inp[i], [motion_part(enc.conv, disp, c, d, m), *coarser])
    return net, mask(net[i]), disp_head(head, net[i])


def _update_mix2_forward(
    self: nn.Module,
    net: list,
    inp: list,
    disp: torch.Tensor,
    corr: torch.Tensor,
    disp_mono: torch.Tensor,
    corr_mono: torch.Tensor,
) -> tuple[list, torch.Tensor, torch.Tensor]:
    """`BasicMultiUpdateBlock_mix2`'s 1/4 update, as `_update_forward`; `corr` = `[lookup | zeros | warped error]`."""
    stereo, mono = motion_fill(self.encoder, disp, corr), motion_fill(self.encoder, disp_mono, corr_mono, "_mono")
    conv_gru(self.gru04, net[0], inp[0], [stereo, mono, ("interp", net[1])])
    return net, self.mask_feat_4(net[0]), disp_head(self.disp_head, net[0])


def _norm_forward(self: nn.LayerNorm, x: torch.Tensor) -> torch.Tensor:
    return torch_ln.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps, every=True)


def pad_lookup_convs(part: nn.Module) -> None:
    """Zero weights for the zeros behind `monster_gwc.lookup`'s channels."""
    for m in part.modules():
        if base_type(m) is update.BasicMotionEncoder:
            prepare_lookup_conv(m.convc1)
        elif base_type(m) is update.BasicMotionEncoder_mix2:
            for conv in (m.convc1, m.convc1_mono):
                lookup, error = conv.weight.data.split((conv.in_channels - 96, 96), 1)
                conv.weight.data = torch.cat((pad8(lookup), error), 1)


def prepare_part(part: nn.Module, device: torch.device) -> None:
    """Route the convs, norms, activations and update blocks of an fp16 channels-last `part` through the kernels."""
    pad_lookup_convs(part)
    for m in part.modules():
        t = base_type(m)
        if t is submodule.BasicConv:
            prepare_basic_conv(m)
        elif t is submodule.BasicConv_IN:
            override(m, basic_conv_in_forward)
        elif t is submodule.Conv2x:
            override(m, conv2x_forward)
        elif t is update.BasicMultiUpdateBlock:
            override(m, _update_forward)
        elif t is update.BasicMultiUpdateBlock_mix2:
            override(m, _update_mix2_forward)
    merge_gru_zr(*[m for m in part.modules() if base_type(m) is update.ConvGRU])
    cnn_kernels.fuse_acts(part)
    cnn_kernels.prepare_generic(part, device)


@torch.no_grad()
def prepare_kernels(model: Monster, device: torch.device) -> Monster:
    """The portable fp16 preparation, the fp16 DINOv2 and the convs on the fused kernels.

    Raises:
        KernelUnavailableError: A kernel library (or cuDNN) cannot be used on `device`.
        RuntimeError: No conv was routed through the kernels (the module tree changed).
    """
    cnn_kernels.load(device)
    for library in (stereo_ops, monster_gwc, igevpp, torch_ln):
        library.load(device)
    prepare_lookup_conv(model.stem_2[0].conv)  # reads the images as `norm_pad_pair` writes them, 8 channels
    model._stats = torch.full((2, 3), 0.5, device=device)  # `norm_pad_pair`: 2 x - 1
    prepare(model, half=True, channels_last=True)
    use_fast_vit(model.mono_encoder, fused=dpt_fused.load(device))
    for m in model.mono_encoder.modules():
        if isinstance(m, nn.LayerNorm):
            override(m, _norm_forward)
    for name, child in model.named_children():
        if name != "mono_encoder":
            prepare_part(child, device)
    if not any(getattr(m, "_hacc", False) for m in model.modules()):
        msg = "RT-MonSter++ kernels: no conv was routed through the fused kernels"
        raise RuntimeError(msg)
    return model


def _mono(
    m: Monster, left: torch.Tensor, right: torch.Tensor, pads: tuple[int, int, int, int]
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """`Monster.infer_mono`: the left images' disparities at 1/2 and both images' features at 1/4, 1/8 and 1/16."""
    b, h, w = len(left), left.shape[2] + pads[2] + pads[3], left.shape[3] + pads[0] + pads[1]
    x = monster_gwc.mono_input(left, right, pads)
    side = x.shape[-1] // 14
    layers = m.mono_encoder.get_intermediate_layers(
        x, m.intermediate_layer_idx[m.args.encoder], return_class_token=True
    )
    disp = F.relu(m.mono_decoder(tuple([t[:b] for t in layer] for layer in layers), side, side)).float()
    disp = F.interpolate(disp, size=(h // 2, w // 2), mode="bilinear", align_corners=False)
    maps = zip(m.feat_decoder(layers, side, side), (4, 8, 16), strict=False)
    return disp, [F.interpolate(t, size=(h // s, w // s), mode="bilinear", align_corners=False) for t, s in maps]


def forward_kernels(
    m: Monster, left: torch.Tensor, right: torch.Tensor, pads: tuple[int, int, int, int]
) -> torch.Tensor:
    """The test-mode forward of raw `[0, 1]` images `[B, 3, H, W]`, padded by `pads` (`F.pad` order, edges repeated).

    Returns the fp32 disparity of the padded images, `[B, H', W']`. Both images' features run as one batch.
    """
    b, bins = len(left), m.args.max_disp // 16
    mono, features = _mono(m, left, right, pads)
    size = [2 * n for n in mono.shape[2:]]
    monos = [F.interpolate(mono, size=[n // s for n in size], mode="bilinear", align_corners=False) for s in (16, 8, 4)]
    del mono
    x = stereo_ops.norm_pad_pair(stereo_ops.load(left.device), left, right, m._stats, pads=pads)
    stems = []  # 1/16, 1/8, 1/4, 1/2
    for stem in (m.stem_2, m.stem_4, m.stem_8, m.stem_16):
        x = stem(x)
        stems.insert(0, x)
    contexts = m.feat_transfer_cnet([f[:b] for f in features], [s[:b] for s in stems[:3]])
    features = _joined_features(m.feat_transfer, features, stems)
    net = [torch.tanh(c[0]) for c in contexts]
    inp = [conv(torch.relu(c[1])) for c, conv in zip(contexts, m.context_zqr_convs, strict=True)]
    del contexts, x

    disp = mask = up = None
    for i, update_block in enumerate(m.update_block_list):
        both = features[i]
        features[i] = None
        match = m.desc(m.conv_list[i](both))
        fl, fr, ml, mr = both[:b], both[b:], match[:b], match[b:]
        if i:
            volume = monster_gwc.local_volume(ml, mr, up, m.ndisps[i - 1], m.disp_interval_pixel[i - 1])
        else:
            volume = gwc_volume96(ml, mr, bins)
        volume = m.cost_agg[i](m.corr_feature_att_list[i](m.corr_stem(volume), fl))
        if i:
            disp = up
        else:
            prob = F.softmax(m.classifier(volume).squeeze(1).float(), dim=1)
            disp = submodule.disparity_regression(prob, bins)
        at = {"radius": m.args.corr_radius[i], "local": i > 0}
        for last in (False, True) if i == 2 else (False,):  # upstream's schedule: 1, 1 and 2 updates
            monos[i] = fit(monos[i], disp)
            if last:  # both branches (the mono one's result is unused)
                corrs = []
                for d in (disp, monos[i]):
                    corrs.append(monster_gwc.lookup(volume, ml, mr, d, room=fl.shape[1], **at))
                    monster_gwc.warp_sub(fr, fl, d, corrs[-1], corrs[-1].shape[1] - fl.shape[1])
                net, mask, delta = m.update_block_mix_stereo(net, inp, disp, corrs[0], monos[i], corrs[1])
                del corrs
            else:
                corr = monster_gwc.lookup(volume, ml, mr, disp, **at)
                net, mask, delta = update_block(net, inp, corr, disp, monos[i], i == 2, i >= 1)
                del corr
            disp = disp + delta.float()
        del both, match, fl, fr, ml, mr, volume
        if i < 2:
            up = stereo_ops.convex_upsample(disp, m.spx_gru_list[i](m.spx_gru_2x[i](mask, stems[i + 1][:b])), 2.0)
    return stereo_ops.convex_upsample(disp, m.spx_gru(m.spx_2_gru(mask, stems[3][:b])), 4.0)[:, 0]
