"""Sapiens2 pose network (Sapiens2 ViT + `PoseHeatmapHead`) with the state-dict names of the released safetensors.

Ported from facebookresearch/sapiens2 (`sapiens/pose/src/models/heads/pose_heatmap_head.py`,
`sapiens/pose/src/models/core/pose_topdown_estimator.py`; Sapiens2 License, see LICENSE). The backbone is the
segmentation family's (`fastforks.segmentation.models.sapiens2.net`: the same `Sapiens2` ViT, `out_type="featmap"`);
the head is upstream's `SegHead` layout with other widths: 2 x (4 x 4 stride-2 transposed conv, no bias, +
InstanceNorm + SiLU), 3 x (1 x 1 conv + InstanceNorm + SiLU) and a 1 x 1 conv to one heatmap per keypoint
(`conv_pose`), at a quarter of the input size.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from fastforks.segmentation.models.sapiens2.net import Backbone, DecodeHead

if TYPE_CHECKING:
    from fastforks.segmentation.models.sapiens2.params import Arch


class PoseHead(DecodeHead):
    """Upstream `PoseHeatmapHead`: `SegHead`'s layers with the last conv named `conv_pose`."""

    def __init__(self, a: Arch) -> None:
        """Layers of the card's widths, `num_classes` heatmaps."""
        super().__init__(a)
        self.conv_pose = self._modules.pop("conv_seg")

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        """Feature map -> heatmaps at 4 x its size."""
        return self.conv_pose(self.conv_layers(self.deconv_layers(f)))  # ty: ignore[call-non-callable]


class Sapiens2Pose(nn.Module):
    """Upstream `PoseTopdownEstimator` (same state-dict names)."""

    def __init__(self, a: Arch) -> None:
        """Untrained network of shape `a`."""
        super().__init__()
        self.backbone: Backbone = Backbone(a)
        self.decode_head: PoseHead = PoseHead(a)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalised crops `[B, 3, H, W]` (multiples of 16) -> heatmaps `[B, K, H / 4, W / 4]`."""
        return self.decode_head(self.backbone(x))
