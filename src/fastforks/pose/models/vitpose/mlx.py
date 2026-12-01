"""ViTPose on Apple MLX: NumPy in and out, no torch on a warm conversion cache.

An array runner (`Runner.arrays = "numpy"`): the crops (the unbiased bilinear warp, `shared.topdown.host`), the DARK
decoding and the mapping back to the image run in NumPy, the network is `mlx_net` read from the conversion cache
(`mlx_port.recorded`: the first load of a variant converts the checkpoint, which imports torch). `model.py` keeps the
torch runners.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks.pose._runner import HostTopDown
from fastforks.shared.topdown import host as topdown

from .params import CLIP, PADDING, RADIUS, SIGMA, Params

if TYPE_CHECKING:
    from fastforks.pose._runner import Context

__all__ = ["RUNNERS", "MlxPortable", "crop_boxes"]


def crop_boxes(boxes: np.ndarray, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """(centres `[P, 2]`, crop sizes `[P, 2]` w, h in pixels) of `x0, y0, x1, y1` boxes for a `height x width` net."""
    wh = boxes[:, 2:] - boxes[:, :2]
    centre = boxes[:, :2] + wh * 0.5
    aspect = np.float32(width / height)
    w, h = wh[:, 0], wh[:, 1]
    wide = w > aspect * h
    size = np.stack([np.where(wide, w, h * aspect), np.where(wide, w / aspect, h)], 1)
    return centre.astype(np.float32), (size * PADDING).astype(np.float32)


class MlxPortable(HostTopDown):
    """Apple MLX: the network written in MLX operations (float32 or float16 trunk, float32 heatmaps)."""

    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache."""
        super().__init__(ctx)
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415

        self.mlx = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda net: mlx_net.network(net, ctx.dtype),
            real=lambda: self.real(ctx),
            skeleton=lambda: self.skeleton(ctx),
            sources=mlx_net.SOURCES,
        )

    def real(self, ctx: Context) -> Any:  # noqa: ANN401 - a torch module
        """The PyTorch network with the checkpoint loaded: float32, CPU."""
        from .model import _network  # noqa: PLC0415 - torch

        return _network(ctx)

    def skeleton(self, ctx: Context) -> Any:  # noqa: ANN401 - a torch module
        """The same network without weights."""
        from .model import _skeleton  # noqa: PLC0415 - torch

        return _skeleton(ctx.params)

    def heatmaps(self, crops: np.ndarray) -> np.ndarray:
        """float32 heatmaps `[P, K, h / 4, w / 4]` of crops `[P, 3, h, w]` in [0, 1]."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        return np.array(self.mlx(mx.array(np.ascontiguousarray(crops, np.float32))), copy=False)

    def regions(self, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # ty: ignore[invalid-method-override]
        """Crop centres and sizes of the person boxes."""
        return crop_boxes(boxes, self.ctx.params.height, self.ctx.params.width)

    def crops(  # ty: ignore[invalid-method-override]
        self, image: np.ndarray, centre: np.ndarray, size: np.ndarray
    ) -> np.ndarray:
        """Crops in [0, 1] at the network size."""
        return topdown.unbiased_crop(image, centre, size, self.ctx.params.height, self.ctx.params.width)

    def people(  # ty: ignore[invalid-method-override]
        self, crops: np.ndarray, centre: np.ndarray, size: np.ndarray
    ) -> dict[str, np.ndarray]:
        """DARK heatmap decoding, mapped back to the input."""
        hm = self.heatmaps(crops)
        coords, score = topdown.dark(hm, SIGMA, RADIUS, CLIP)
        h, w = hm.shape[-2:]
        scale = np.stack([size[:, 0] / (w - 1), size[:, 1] / (h - 1)], 1)
        kp = coords * scale[:, None] + (centre - size * 0.5)[:, None]
        return {"keypoints": kp.astype(np.float32), "keypoint_scores": score, "scores": score.mean(1)}


RUNNERS = {"portable_mlx": MlxPortable}
