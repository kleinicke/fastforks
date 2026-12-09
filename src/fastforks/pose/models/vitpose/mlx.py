"""ViTPose on Apple MLX: NumPy in and out, no torch on a warm conversion cache.

An array runner (`Runner.arrays = "numpy"`): the crops (the unbiased bilinear warp, one Metal kernel of
`shared.topdown.mlx_crop`) stay on the GPU through the network, the DARK decoding (the blur only around each peak) and
the mapping back to the image run in NumPy; the network is `mlx_net` read from the conversion cache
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
    from fastforks._core.mlx import mx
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


def unbiased_crop_mlx(image: np.ndarray, centre: np.ndarray, size: np.ndarray, height: int, width: int) -> mx.array:
    """`topdown.unbiased_crop` as one Metal kernel: an unevaluated MLX array (evaluated with the network)."""
    from fastforks.shared.topdown import mlx_crop  # noqa: PLC0415 - imports mlx

    ih, iw = image.shape[-2:]
    ramp = np.arange(width, dtype=np.float32) / (width - 1)
    x = (centre[:, 0, None] - size[:, 0, None] * 0.5 + ramp * size[:, 0, None]).astype(np.float32)
    ramp = np.arange(height, dtype=np.float32) / (height - 1)
    y = (centre[:, 1, None] - size[:, 1, None] * 0.5 + ramp * size[:, 1, None]).astype(np.float32)
    inx, iny = (x >= 0) & (x <= iw - 1), (y >= 0) & (y <= ih - 1)
    x, y = x.clip(0, iw - 1).astype(np.float32), y.clip(0, ih - 1).astype(np.float32)
    image = np.ascontiguousarray(image, None if image.dtype == np.uint8 else np.float32)
    return mlx_crop.unbiased(image, x, y, inx, iny)


class MlxPortable(HostTopDown):
    """Apple MLX: the network written in MLX operations (float32 or float16 trunk, float32 heatmaps)."""

    uint8_input = True  # the crops read the 8-bit levels: uint8 images need no float32 copy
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

    def heatmaps(self, crops: mx.array) -> np.ndarray:
        """float32 heatmaps `[P, K, h / 4, w / 4]` of crops `[P, 3, h, w]` in [0, 1]."""
        return np.array(self.mlx(crops), copy=False)

    def regions(self, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # ty: ignore[invalid-method-override]
        """Crop centres and sizes of the person boxes."""
        return crop_boxes(boxes, self.ctx.params.height, self.ctx.params.width)

    def crops(  # ty: ignore[invalid-method-override]
        self, image: np.ndarray, centre: np.ndarray, size: np.ndarray
    ) -> mx.array:
        """Crops in [0, 1] at the network size, on the GPU."""
        return unbiased_crop_mlx(image, centre, size, self.ctx.params.height, self.ctx.params.width)

    def join(self, crops: list[mx.array]) -> mx.array:
        """The crops of several images as one batch."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        return mx.concatenate(crops)

    def people(  # ty: ignore[invalid-method-override]
        self, crops: mx.array, centre: np.ndarray, size: np.ndarray
    ) -> dict[str, np.ndarray]:
        """DARK heatmap decoding, mapped back to the input."""
        hm = self.heatmaps(crops)
        coords, score = topdown.dark(hm, SIGMA, RADIUS, CLIP)
        h, w = hm.shape[-2:]
        scale = np.stack([size[:, 0] / (w - 1), size[:, 1] / (h - 1)], 1)
        kp = coords * scale[:, None] + (centre - size * 0.5)[:, None]
        return {"keypoints": kp.astype(np.float32), "keypoint_scores": score, "scores": score.mean(1)}


RUNNERS = {"portable_mlx": MlxPortable}
