"""Local CUDA graph calibration for fixed-prompt depth and surface normal networks."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks.shared.cuda_graphs import SmallShapeGraphs, TunableImageStage

if TYPE_CHECKING:
    import torch


class DiffusionStage(TunableImageStage["torch.Tensor"]):
    """Capture only repeated input shapes and keep one denoising workspace at a time."""

    _max_graph_pixels = 2560 * 1440

    def _make_graphs(self) -> SmallShapeGraphs[torch.Tensor]:
        # A separate eager module call can replace the last seeded noise draw. Warm
        # this shape on the capture stream so a redraw never runs inside capture.
        return SmallShapeGraphs(self._forward_crop, pixels=self._max_graph_pixels, one_shape=True)
