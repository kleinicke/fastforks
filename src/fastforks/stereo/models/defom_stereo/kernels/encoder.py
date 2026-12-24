"""fp16 channels-last fnet / cnet for the DEFOM kernels path (port of `fastbb.raft.optimize_encoder`, spec "fp16-hacc").

What changes in `BasicEncoder` / `MultiBasicEncoder`:
  - eval BatchNorm folded into the conv in front of it (the cnet; `conv1/norm1`, `conv2/norm2`, `conv/norm1` pairs and
    the `Sequential(conv, norm)` shortcut of a ResidualBlock)
  - InstanceNorm2d (the fnet): the biases of the convs in front of them dropped (the norm cancels them), the fastbb
    kernels, fp32 statistics in one read and one apply pass on the NHWC activation (no layout copies); in a
    ResidualBlock the ReLUs and the residual add are fused into the apply passes
  - weights fp16 channels-last, the convs on the fused conv (`cudnn_hacc`), the cnet's ReLUs and residuals in them; the
    encoder casts its image input to fp16 channels-last and returns fp16 channels-last

Anything that does not fit (an unexpected norm, a channel count % 8 != 0, ...) raises: there is no PyTorch fallback.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from fastforks._core.patch import base_type, is_base, override
from fastforks.kernels import cudnn_hacc, fastbb
from fastforks.shared.bn_fold import fold_conv_bn
from fastforks.shared.cnn_kernels import ACT, CL
from fastforks.shared.instance_norm import instance_norm, is_in_resblock, resblock_forward

_SCALE = 2.0**-7  # of the DPT feature head's maps
_PAIRS = (("conv1", "norm1"), ("conv2", "norm2"), ("conv", "norm1"))


def _fold(conv: nn.Module, bn: nn.Module) -> None:
    with torch.no_grad():
        w, b = fold_conv_bn(
            conv.weight, conv.bias, bn.weight if bn.affine else None, bn.bias if bn.affine else None,
            bn.running_mean, bn.running_var, bn.eps, div=True, dtype_out=conv.weight.dtype,
        )  # fmt: skip
        conv.weight.data = w
        conv.bias = nn.Parameter(b)


def _foldable(bn: nn.Module) -> bool:
    return is_base(bn, nn.BatchNorm2d) and bn.track_running_stats and not bn.training


def fold_bn(module: nn.Module) -> int:
    """Fold the eval BatchNorm2d after a conv (RAFT block layouts) into that conv; returns how many."""
    n = 0
    for m in list(module.modules()):
        for c, b in _PAIRS:
            conv, bn = getattr(m, c, None), getattr(m, b, None)
            if is_base(conv, nn.Conv2d) and _foldable(bn):
                _fold(conv, bn)
                setattr(m, b, nn.Identity())
                n += 1
        if isinstance(m, nn.Sequential):
            ch = list(m.children())
            for i in range(len(ch) - 1):
                if is_base(ch[i], nn.Conv2d) and _foldable(ch[i + 1]):
                    _fold(ch[i], ch[i + 1])
                    m[i + 1] = nn.Identity()
                    n += 1
    return n


# ------------------------------------------------------------------------------------------------ convs
def _cast(v: object) -> object:
    if isinstance(v, torch.Tensor):
        return v.half().contiguous(memory_format=CL)
    return type(v)(map(_cast, v)) if isinstance(v, (list, tuple)) else v


def _encoder_forward(self: nn.Module, x: object, *a: object, **kw: object) -> torch.Tensor:
    return base_type(self).forward(self, _cast(x), *a, **kw)


def _conv_block(self: Any, x: torch.Tensor) -> torch.Tensor:  # noqa: ANN401 - a `ConvBlock` with its BatchNorm folded
    return cudnn_hacc.module_conv(self.conv, x, act=ACT["relu"])


def drop_normalized_biases(module: nn.Module) -> int:
    """Remove the bias of each conv whose output goes straight into an InstanceNorm2d; returns how many.

    The norm subtracts each channel's mean over the image, so a per-channel constant added before it cancels: the
    conv's separate bias pass (`add_` over the largest activations of the fnet) does nothing but round. The pairs are
    those `fold_bn` folds (`conv1/norm1`, `conv2/norm2`, `conv/norm1`) and a ResidualBlock's `Sequential(conv, norm)`.
    """
    n = 0
    for m in module.modules():
        pairs = [(getattr(m, c, None), getattr(m, b, None)) for c, b in _PAIRS]
        if isinstance(m, nn.Sequential) and len(m) == 2:  # the downsample shortcut
            pairs.append((m[0], m[1]))
        for conv, norm in pairs:
            if is_base(conv, nn.Conv2d) and conv.bias is not None and is_base(norm, nn.InstanceNorm2d):
                conv.bias = None
                n += 1
    return n


def optimize_encoder(enc: nn.Module) -> dict[str, int]:
    """Convert a DEFOM fnet / cnet in place (see the module docstring); returns counts of what was converted.

    The first positional argument (the image, or a list of them) is cast to fp16 channels-last; others pass through.
    """
    enc.eval()
    mods: list[Any] = list(enc.modules())
    info = {"folded_bn": fold_bn(enc), "dropped_biases": drop_normalized_biases(enc), "instance_norm": 0, "blocks": 0}
    blocks = {"ResidualBlock": cudnn_hacc.raft_block, "ConvBlock": _conv_block}
    for m in mods:
        if is_base(m, nn.InstanceNorm2d):
            if m.affine or m.track_running_stats:
                msg = "DEFOM kernels encoder: instance norms without affine / running statistics only"
                raise NotImplementedError(msg)
            override(m, instance_norm)
            info["instance_norm"] += 1
        elif isinstance(m, nn.GroupNorm):
            msg = "DEFOM kernels encoder: GroupNorm encoders are not supported (norm_fn must be batch or instance)"
            raise NotImplementedError(msg)
    for m in mods:
        folded = blocks.get(base_type(m).__name__) if is_base(getattr(m, "norm1", None), nn.Identity) else None
        if folded or is_in_resblock(m):
            override(m, folded or resblock_forward)
            info["blocks"] += 1
    info["convs"] = cudnn_hacc.route_convs(enc.half().modules())
    override(enc, _encoder_forward)
    return info


def prepare_encoders(model: nn.Module) -> None:
    """fnet, cnet and the DPT heads of a DEFOMStereo `model` (eval, on its device) in fp16."""
    device = next(model.fnet.parameters()).device
    cudnn_hacc.load(device)
    fastbb.load(device)
    da = model.defomencoder.depth_anything
    # The feature head's maps reach 2.7e5 and the conv on them 2.2e6. The head is linear and ReLUs: it runs on `_SCALE`
    # times its input. The norm behind `convd` removes the factor, the context encoder's convs take it back.
    with torch.no_grad():
        for m in da.depth_feat.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)) and m.bias is not None:
                m.bias *= _SCALE
        for m in da.depth_feat.projects:
            m.weight *= _SCALE
        for m in (model.cnet.conv08, model.cnet.conv16, model.cnet.conv32):
            m.conv.weight /= _SCALE
    model.fnet.convd.norm1.eps *= _SCALE**2
    for head in (da.depth_feat, da.depth_head):
        cudnn_hacc.route_convs(head.half().modules())
    optimize_encoder(model.fnet)
    optimize_encoder(model.cnet)


__all__ = ["drop_normalized_biases", "optimize_encoder", "prepare_encoders"]
