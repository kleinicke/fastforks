"""Fused CUDA convolutions for DeDoDe encoders and refiners."""

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn

from fastforks._core.patch import override
from fastforks.shared import cnn_kernels
from fastforks.shared.dedode import VGG, ConvRefiner, Descriptor, Detector, VGGDINOv2


def prepare(network: Detector | Descriptor, device: torch.device) -> None:
    """Prepare one VGG encoder and its convolutional decoder for half-precision inference."""
    encoder = network.encoder
    vgg = encoder.vgg if isinstance(encoder, VGGDINOv2) else encoder
    vgg.layers = nn.Sequential(*vgg.layers)
    cnn_kernels.prepare_generic(vgg, device)
    _folded_relu(vgg.layers)
    override(vgg, _vgg_forward)
    for block in network.decoder.modules():
        if isinstance(block, ConvRefiner):
            cnn_kernels.prepare_generic(block, device)
            cnn_kernels.fuse_narrow(block, 32)
            _folded_relu(block.block1)
            override(block, _refiner_forward)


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


def _refiner_forward(self: ConvRefiner, feats: torch.Tensor) -> torch.Tensor:
    """`ConvRefiner.forward` on an fp16 channels-last input."""
    x0 = self.block1(feats.half().contiguous(memory_format=torch.channels_last))
    return self.out_conv(_residual(self, x0))


def _residual(layer: ConvRefiner, x0: torch.Tensor) -> torch.Tensor:
    """Reuse the last private convolution output, rounding the addition and division separately."""
    return layer.hidden_blocks(x0).add_(x0).div_(1.4)


def _resize_context(context: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Round the context before concatenation, keeping the feature map and packed input in fp16."""
    # The half and float CUDA bilinear kernels agree on the exact 2x grid. Odd sizes can round
    # differently, so preserve the original float interpolation whenever either ratio differs.
    h, w = context.shape[-2:]
    source = context if size == (2 * h, 2 * w) else context.float()
    return F.interpolate(source, size, mode="bilinear", align_corners=False).half()


def detector_logits(
    detector: Detector,
    image: torch.Tensor,
    *,
    resize: Callable[[torch.Tensor, tuple[int, int]], torch.Tensor] = _resize_context,
) -> torch.Tensor:
    """Decode DaD and DeDoDe logits in float32 without retaining the packed maps through the hidden blocks."""
    features, sizes = detector.encoder(image)
    features = list(features)
    logits = context = None
    for i, layer in enumerate(detector.decoder.layers.values()):
        pack = features.pop()
        if context is not None:
            pack = torch.cat((pack, context), dim=1)
        del context
        x0 = layer.block1(pack)
        del pack
        hidden = _residual(layer, x0)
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
            context = resize(context, size)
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
