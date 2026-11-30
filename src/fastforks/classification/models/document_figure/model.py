"""Docling DocumentFigureClassifier: the Hugging Face EfficientNet-B0 checkpoint run in timm's EfficientNet-B0.

The Hugging Face network is the TensorFlow EfficientNet-B0 (asymmetric "same" padding of the stride-2 convolutions,
swish, BatchNorm eps 1e-3, squeeze-excite on the block input width): timm's `tf_efficientnet_b0`. Only the checkpoint's
keys are renamed (its blocks are one flat list, timm's are stages of blocks).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import torch

from fastforks._core.checkpoint import load_strict
from fastforks._core.labels import label_set
from fastforks.shared import libnet

if TYPE_CHECKING:
    from fastforks._core.runner import Context

_REPEATS = (1, 2, 2, 3, 3, 4, 1)  # blocks per stage (`num_block_repeats` of the checkpoint's config)
_STEM = (
    (r"^efficientnet\.embeddings\.convolution\.", "conv_stem."),
    (r"^efficientnet\.embeddings\.batchnorm\.", "bn1."),
    (r"^efficientnet\.encoder\.top_conv\.", "conv_head."),
    (r"^efficientnet\.encoder\.top_bn\.", "bn2."),
    (r"^classifier\.", "classifier."),
)
_BLOCK = re.compile(r"^efficientnet\.encoder\.blocks\.(\d+)\.(.*)$")
# (expanding block, depth-separable block 0 of stage 0) names of each part
_PART = (
    (r"^expansion\.expand_conv\.", "conv_pw."),
    (r"^expansion\.expand_bn\.", "bn1."),
    (r"^depthwise_conv\.depthwise_conv\.", "conv_dw."),
    (r"^depthwise_conv\.depthwise_norm\.", "bn2."),
    (r"^squeeze_excite\.reduce\.", "se.conv_reduce."),
    (r"^squeeze_excite\.expand\.", "se.conv_expand."),
    (r"^projection\.project_conv\.", "conv_pwl."),
    (r"^projection\.project_bn\.", "bn3."),
)
_DS_PART = {"conv_dw.": "conv_dw.", "bn2.": "bn1.", "conv_pwl.": "conv_pw.", "bn3.": "bn2."}  # stage 0: no expansion


def _stage_block(flat: int) -> tuple[int, int]:
    for stage, n in enumerate(_REPEATS):
        if flat < n:
            return stage, flat
        flat -= n
    msg = f"block index {flat} beyond the {sum(_REPEATS)} blocks of EfficientNet-B0"
    raise KeyError(msg)


def timm_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The `EfficientNetForImageClassification` state dict with timm `EfficientNet` keys."""
    out = {}
    for k, v in sd.items():
        if m := _BLOCK.match(k):
            stage, block = _stage_block(int(m[1]))
            rest = m[2]
            for pat, rep in _PART:
                rest = re.sub(pat, rep, rest)
            if stage == 0:  # the depth-separable block: conv_dw, bn1, se, conv_pw, bn2
                rest = next((rep + rest[len(p) :] for p, rep in _DS_PART.items() if rest.startswith(p)), rest)
            out[f"blocks.{stage}.{block}.{rest}"] = v
            continue
        for pat, rep in _STEM:
            k = re.sub(pat, rep, k)  # noqa: PLW2901 - each pattern renames one key prefix
        out[k] = v
    return out


def _static_same(net: torch.nn.Module, size: int) -> None:
    """Replace timm's input-size dependent `Conv2dSame` by fixed padding for `size` x `size` inputs.

    Stride-1 convs pad symmetrically (a plain padded `Conv2d`, which the kernels fuse); stride-2 convs pad
    asymmetrically (one `ZeroPad2d` in front of an unpadded `Conv2d`).
    """
    layers = libnet.timm().layers
    Conv2dSame, get_same_padding = layers.Conv2dSame, layers.padding.get_same_padding  # noqa: N806

    same = {n: m for n, m in net.named_modules() if isinstance(m, Conv2dSame)}
    sizes = {}
    hooks = [
        m.register_forward_pre_hook(lambda _m, a, n=n: sizes.__setitem__(n, a[0].shape[-2:])) for n, m in same.items()
    ]
    with torch.no_grad():
        net(torch.zeros(1, 3, size, size))
    for h in hooks:
        h.remove()
    for name, m in same.items():
        pads = [
            get_same_padding(int(sizes[name][i]), m.weight.shape[2 + i], m.stride[i], m.dilation[i]) for i in range(2)
        ]  # (height, width) total padding
        pad = (pads[1] // 2, pads[1] - pads[1] // 2, pads[0] // 2, pads[0] - pads[0] // 2)  # left, right, top, bottom
        conv = torch.nn.Conv2d(
            m.in_channels, m.out_channels, m.kernel_size, m.stride, 0, m.dilation, m.groups, m.bias is not None
        )
        conv.load_state_dict(m.state_dict())
        if pad[0] == pad[1] and pad[2] == pad[3]:
            conv.padding = (pad[2], pad[0])
            new = conv
        else:
            new = torch.nn.Sequential(torch.nn.ZeroPad2d(pad), conv)
        parent = net.get_submodule(name.rpartition(".")[0]) if "." in name else net
        setattr(parent, name.rpartition(".")[2], new)


def network(ctx: Context) -> torch.nn.Module:
    """The timm EfficientNet-B0 with the checkpoint's weights (CPU, eval)."""
    classes = len(label_set(ctx.variant.output_info["label_set"]))
    net = libnet.timm().create_model(ctx.params.arch, pretrained=False, num_classes=classes)
    load_strict(net, timm_state_dict(ctx.state_dict(strip="")), f"{ctx.variant.ref} checkpoint")
    net.eval()
    _static_same(net, ctx.variant.io.resize)
    return net.eval()  # the replacement convolutions are new modules, in train mode


class Portable(libnet.Portable):
    """Plain PyTorch through `fastforks._optimize`."""

    network = staticmethod(network)


class Kernels(libnet.Kernels):
    """Our kernels through `fastforks._optimize`."""

    network = staticmethod(network)


class Mlx(libnet.Mlx):
    """Apple MLX: the same adapted network through the generic MLX translation."""

    network = staticmethod(network)


RUNNERS = {"portable": Portable, "kernels": Kernels, "portable_mlx": Mlx, "kernels_mlx": Mlx}
