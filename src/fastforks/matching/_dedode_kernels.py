"""Fused CUDA convolutions and ViT blocks for DeDoDe encoders and refiners."""

from typing import cast

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.patch import override
from fastforks._optimize import conv_ops
from fastforks.kernels import dpt_fused
from fastforks.shared import cnn_kernels
from fastforks.shared.dedode import VGG, ConvRefiner, Descriptor, Detector, VGGDINOv2
from fastforks.shared.depth_anything_v2 import use_fast_vit


def prepare(network: Detector | Descriptor, device: torch.device) -> None:
    """Prepare one VGG encoder and its convolutional decoder for half-precision inference."""
    encoder = network.encoder
    vgg = encoder
    if isinstance(encoder, VGGDINOv2):
        vgg = encoder.vgg
        use_fast_vit(encoder.dinov2[0], cache_pos=False, fused=dpt_fused.load(device))
        override(encoder, _vgg_dinov2_forward)
    vgg.layers = nn.Sequential(*vgg.layers)
    cnn_kernels.prepare_generic(vgg, device)
    _folded_relu(vgg.layers)
    override(vgg, _vgg_forward)
    context = 0  # channels of the coarser scale's context
    for layer in network.decoder.layers.values():
        cnn_kernels.prepare_generic(layer, device)
        for block in (layer.block1, *layer.hidden_blocks):
            _folded_relu(cast("nn.Sequential", block))
        if context:
            w = _first_conv(layer)[0].weight
            layer.parts = [
                p.clone(memory_format=torch.channels_last) for p in w.split([w.shape[1] - context, context], 1)
            ]
            w.data = w.new_empty(0)
        override(layer, _refiner_first, "first")
        override(layer, _refiner_hidden, "hidden")
        override(layer, _refiner_forward)
        context = layer.out_conv.out_channels - network.decoder.num_prototypes


def _vgg_forward(self: VGG, x: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Size]]:
    """`VGG.forward` on an fp16 channels-last input."""
    x = x.half().contiguous(memory_format=torch.channels_last)
    feats, sizes = [], []
    for layer in self.layers:
        if isinstance(layer, nn.MaxPool2d):
            feats.append(x)
            sizes.append(x.shape[-2:])
        x = layer(x)
    return feats, sizes


def _vgg_dinov2_forward(self: VGGDINOv2, x: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Size]]:
    """`VGGDINOv2.forward` with the fused fp16 blocks."""
    feats, sizes = self.vgg(x)
    (grid,) = self.dinov2[0].get_intermediate_layers(x, 1, reshape=True)
    return [*feats, grid], [*sizes, grid.shape[-2:]]


def _first_conv(layer: ConvRefiner) -> tuple[nn.Conv2d, torch.Tensor | None, torch.Tensor | None]:
    """The first conv and its BatchNorm's scale and shift (`None`: folded into the conv)."""
    m = layer.block1[0]
    return (m.conv, m.s, m.t) if isinstance(m, cnn_kernels.FusedConvBN) else (cast("nn.Conv2d", m), None, None)


def _refiner_first(self: ConvRefiner, feats: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
    """`ConvRefiner.first`, fp16 channels-last: a conv for each of the two maps instead of joining them."""
    feats = feats.half().contiguous(memory_format=torch.channels_last)
    if context is None:
        return self.block1(feats)
    conv, s, t = _first_conv(self)
    bias, relu = conv.bias if s is None else None, conv_ops.RELU
    y = conv_ops.conv_fused(feats, self.parts[0], None, None, (0, 0), (1, 1), 0, scale=s)
    context = context.half()
    y = conv_ops.conv_fused(context, self.parts[1], bias, y, (0, 0), (1, 1), relu, scale=s, shift=t, out=y)
    return self.block1[1:](y)


def _refiner_hidden(self: ConvRefiner, x0: torch.Tensor) -> torch.Tensor:
    """`ConvRefiner.hidden`: the residual and the factor in the last conv."""
    *blocks, last = self.hidden_blocks
    x = x0
    for block in blocks:
        x = block(x)
    conv = last[-1]
    return conv_ops.conv_fused(last[:-1](x), conv.weight, conv.bias, x0, (0, 0), (1, 1), 0, affine=(1 / 1.4, 0.0))


def _refiner_forward(self: ConvRefiner, feats: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
    return self.out_conv(self.hidden(self.first(feats, context)))


def _resize_context(context: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Round the context before concatenation, keeping the feature map and packed input in fp16."""
    # The half and float CUDA bilinear kernels agree on the exact 2x grid. Odd sizes can round
    # differently, so preserve the original float interpolation whenever either ratio differs.
    h, w = context.shape[-2:]
    source = context if size == (2 * h, 2 * w) else context.float()
    return F.interpolate(source, size, mode="bilinear", align_corners=False).half()


def detector_logits(detector: Detector, image: torch.Tensor) -> torch.Tensor:
    """Decode DaD and DeDoDe logits in float32 without retaining the packed maps through the hidden blocks."""
    features, sizes = detector.encoder(image)
    features = list(features)
    logits = context = None
    for i, layer in enumerate(detector.decoder.layers.values()):
        x0 = layer.first(features.pop(), context)
        del context
        hidden = layer.hidden(x0)
        del x0
        result = layer.out_conv(hidden)
        del hidden
        width = detector.decoder.num_prototypes
        delta, context = result[:, :width], result[:, width:]
        del result
        logits = delta.float() if logits is None else logits.add_(delta)
        del delta  # this view would otherwise keep the entire previous scale alive
        if features:
            size = sizes[-2 - i]
            logits = F.interpolate(logits, size, mode="bicubic", align_corners=False)
            context = _resize_context(context, size)
    assert logits is not None  # noqa: S101 - both detectors have nonempty decoders
    return logits


def _conv_relu(self: nn.Conv2d, x: torch.Tensor) -> torch.Tensor:
    return cnn_kernels.conv_ep(self, x, act=cnn_kernels.ACT["relu"])


def _folded_relu(layers: nn.Sequential) -> None:
    """Join the ReLU after an already folded LoMa BatchNorm to the prepared convolution."""
    for i in range(len(layers) - 2):
        conv = layers[i]
        if (
            isinstance(conv, nn.Conv2d)
            and isinstance(layers[i + 1], nn.Identity)
            and isinstance(layers[i + 2], nn.ReLU)
        ):
            override(conv, _conv_relu)
            layers[i + 2] = nn.Identity()
