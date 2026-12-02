"""NLF-L crop network: EfficientNetV2-L, the localizer field and the heatmap decode.

Adapted from `isarandi/nlf` at 29046738a8101c15dc366ab45945b45e40debf17 (MIT, István Sárándi): `nlf/pt/models/`
(`nlf_model.py`, `field.py`, `util.py`) and `nlf/pt/backbones/efficientnet.py` (itself torchvision's EfficientNet
with a padding step before every strided convolution, BSD-3-Clause). Changed: the released large model only, as plain
modules (`host.backbone_state` renames the checkpoint's keys); no training state, no flip augmentation.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .host import (
    BOX_METRES,
    DEPTH,
    EIGEN_SCALE,
    FEATURES,
    FIELD_HIDDEN,
    FOURIER,
    GPS_HIDDEN,
    LINK,
    MAPS,
    POSENC,
    SHIFTED_STAGE,
    SIZE,
    SPAN,
    STAGES,
    STEM,
    STRIDE,
    UNCERTAINTY_BIAS,
    WIDTH,
    backbone_state,
    field_state,
)


class Crops(NamedTuple):
    """The decoded heatmaps of `N` crops and `P` points."""

    pixels: torch.Tensor  # [N, P, 2]: 2D position in crop pixels
    points: torch.Tensor  # [N, P, 3]: metres, up to the unknown translation (xy from the metric map, z from the volume)
    uncertainty: torch.Tensor  # [N, P]: upstream's value before its factor of 3


def _unit(  # noqa: PLR0913 - a convolution's shape
    inputs: int, outputs: int, kernel: int, *, stride: int = 1, groups: int = 1, act: bool = True
) -> nn.Sequential:
    """Convolution (no bias; `kernel // 2` padding unless the caller pads), batch norm and SiLU."""
    layers: list[nn.Module] = [
        nn.Conv2d(inputs, outputs, kernel, stride, kernel // 2, groups=groups, bias=False),
        nn.BatchNorm2d(outputs, eps=1e-3),
    ]
    if act:
        layers.append(nn.SiLU(inplace=True))
    return nn.Sequential(*layers)


class _SqueezeExcite(nn.Module):
    def __init__(self, channels: int, squeeze: int) -> None:
        super().__init__()
        self.fc1 = nn.Conv2d(channels, squeeze, 1)
        self.fc2 = nn.Conv2d(squeeze, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.silu(self.fc1(x.mean((2, 3), keepdim=True)))
        return x * torch.sigmoid(self.fc2(y))


class _Block(nn.Module):
    """Fused-MBConv or MBConv; `shifted`: the strided convolution pads two rows below and two columns right."""

    def __init__(self, stage: tuple[bool, int, int, int, int, int], index: int, *, shifted: bool) -> None:
        """Block `index` of a `STAGES` row: only the first one strides and changes the width."""
        super().__init__()
        fused, expansion, stride, inputs, outputs, _ = stage
        if index:
            stride, inputs = 1, outputs
        hidden = inputs * expansion
        if fused and expansion == 1:
            layers = [_unit(inputs, outputs, 3, stride=stride)]
            strided = 0
        elif fused:
            layers = [_unit(inputs, hidden, 3, stride=stride), _unit(hidden, outputs, 1, act=False)]
            strided = 0
        else:
            layers = [
                _unit(inputs, hidden, 1),
                _unit(hidden, hidden, 3, stride=stride, groups=hidden),
                _SqueezeExcite(hidden, inputs // 4),
                _unit(hidden, outputs, 1, act=False),
            ]
            strided = 1
        self.residual = stride == 1 and inputs == outputs
        self.shifted = strided if shifted else None
        if shifted:
            for module in layers[strided].modules():
                if isinstance(module, nn.Conv2d):
                    module.padding = (0, 0)
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.shifted is None:
            y = self.block(x)
        else:
            y = x
            for i, layer in enumerate(self.block):
                y = layer(F.pad(y, (0, 2, 0, 2)) if i == self.shifted else y)
        return x + y if self.residual else y


class Network(nn.Module):
    """Crops `[N, 3, 384, 384]` (linear light with gamma 0.8 / 2.2, in [0, 1]) -> features `[N, 512, 12, 12]`."""

    def __init__(self) -> None:
        """Uninitialised network (load `backbone_state` of a checkpoint)."""
        super().__init__()
        layers: list[nn.Module] = [_unit(3, STEM, 3, stride=2)]
        for number, stage in enumerate(STAGES):
            blocks = (_Block(stage, i, shifted=i == 0 and number == SHIFTED_STAGE) for i in range(stage[-1]))
            layers.append(nn.Sequential(*blocks))
        layers.append(_unit(STAGES[-1][4], WIDTH, 1))
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Conv2d(WIDTH, LINK, 1, bias=False), nn.BatchNorm2d(LINK, eps=1e-3), nn.SiLU())

    def forward(self, crops: torch.Tensor) -> torch.Tensor:
        """The head's features of the crops, in the network's dtype."""
        return self.head(self.features(2 * crops - 1))


class Field(nn.Module):
    """The localizer field: a canonical body point -> the weights of its `MAPS` output convolutions (float32)."""

    def __init__(self) -> None:
        """Uninitialised field (load `field_state` of a checkpoint)."""
        super().__init__()
        self.fourier = nn.Linear(3, FOURIER, bias=False)
        self.encoding = nn.Sequential(nn.Linear(2 * FOURIER, GPS_HIDDEN), nn.GELU(), nn.Linear(GPS_HIDDEN, POSENC))
        self.predictor = nn.Sequential(
            nn.Linear(POSENC, FIELD_HIDDEN), nn.GELU(), nn.Linear(FIELD_HIDDEN, (FEATURES + 1) * MAPS)
        )

    @torch.inference_mode()
    def forward(self, points: torch.Tensor, nodes: np.ndarray, eigenvalues: np.ndarray) -> tuple[torch.Tensor, ...]:
        """Weights `[P, MAPS, FEATURES]` and biases `[P, MAPS]` of `points` `[P, 3]`, rounded to float16 values.

        Args:
            points: Canonical points on the device, float32.
            nodes: `canonical_nodes3.npy` `[V, 3]`: their bounding box normalises the points.
            eigenvalues: `canonical_eigval3.npy` `[POSENC + 1]` of the body volume's Laplacian.
        """
        low = np.min(nodes, axis=0).astype(np.float32)
        high = np.max(nodes, axis=0).astype(np.float32)
        centre = torch.from_numpy((low + high) / 2).to(points.device)
        extent = torch.from_numpy(high - low).to(points.device)
        waves = self.fourier((points - centre) / extent)
        waves = torch.cat((torch.sin(waves), torch.cos(waves)), -1) * float(1 / np.sqrt(np.float32(2 * FOURIER)))
        scale = torch.from_numpy(np.ascontiguousarray(eigenvalues[1 : POSENC + 1], np.float32)).to(points.device)
        encoded = self.encoding(waves)[..., :POSENC] * torch.rsqrt(scale) * EIGEN_SCALE
        out = self.predictor(encoded).half().float().unflatten(-1, (FEATURES + 1, MAPS))  # upstream stores float16
        return out[:, :-1].permute(0, 2, 1).contiguous(), out[:, -1].contiguous()


def _expectation(p: torch.Tensor, dim: int) -> torch.Tensor:
    """The mean position in [0, 1] along `dim` of probabilities that sum to 1 over the trailing dims."""
    others = tuple(d for d in range(2, p.ndim) if d != dim)
    marginal = p.sum(others)
    return marginal @ torch.linspace(0, 1, marginal.shape[-1], device=p.device, dtype=p.dtype)


def decode(features: torch.Tensor, weights: torch.Tensor, biases: torch.Tensor) -> Crops:
    """Features `[N, 512, h, w]` and the field's weights and biases for `P` points -> `Crops` (float32 outputs)."""
    points = weights.shape[0]
    kernel = weights.reshape(points * MAPS, FEATURES, 1, 1).to(features.dtype)
    logits = F.conv2d(features, kernel, biases.reshape(-1).to(features.dtype)).float()
    logits = logits.unflatten(1, (points, MAPS))  # [N, P, MAPS, h, w]
    n, _, _, h, w = logits.shape
    metric = logits[:, :, 1].reshape(n, points, h * w).softmax(-1).reshape(n, points, h, w)
    volume = logits[:, :, 2:].reshape(n, points, DEPTH * h * w).softmax(-1).reshape(n, points, DEPTH, h, w)
    uncertainty = (logits[:, :, 0] * volume.sum(2)).sum((-1, -2))
    uncertainty = F.softplus(uncertainty) + UNCERTAINTY_BIAS
    pixels = torch.stack((_expectation(volume, 4), _expectation(volume, 3)), -1)
    metric_xy = torch.stack((_expectation(metric, 3), _expectation(metric, 2)), -1)
    metric_xy = (metric_xy * SPAN + STRIDE // 2) * (BOX_METRES / SIZE)
    depth = _expectation(volume, 2) * BOX_METRES
    return Crops(pixels * SPAN + STRIDE // 2, torch.cat((metric_xy, depth[..., None]), -1), uncertainty)


__all__ = ["Crops", "Field", "Network", "backbone_state", "decode", "field_state"]
