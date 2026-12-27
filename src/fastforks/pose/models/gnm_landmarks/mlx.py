"""GNM Prediction's landmark networks on Apple MLX: NumPy in and out, no torch (the converter reads the TFLite file)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks.pose._runner import HostTopDown

from .host import PASSES, SETTLED, crop, iou, next_box, regions
from .params import SIGMA, Params

if TYPE_CHECKING:
    from fastforks._core.mlx import mx
    from fastforks.pose._runner import Context

    from .mlx_net import Network

__all__ = ["RUNNERS", "MlxPortable", "network"]


def network(ctx: Context) -> Network:
    """The network of `ctx` from the conversion cache."""
    from fastforks._core.mlx import converted  # noqa: PLC0415 - imports mlx

    from . import mlx_net  # noqa: PLC0415

    p = ctx.params
    arrays = converted(ctx, mlx_net.LAYOUT, lambda: mlx_net.arrays(ctx.weights()[0], p), dtype=ctx.dtype)
    return mlx_net.Network(arrays, p, ctx.dtype)


class MlxPortable(HostTopDown):
    """GLR in MLX operations; the positions and variances are float32."""

    uint8_input = True  # the crops need no float32 copy of the whole image
    dtypes = ("float32", "float16")
    Params = Params
    locates = True

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache."""
        super().__init__(ctx)
        self.net = network(ctx)

    def regions(self, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # ty: ignore[invalid-method-override]
        """Square crops, 1.2 times the longer side of the box."""
        return regions(boxes)

    def crops(  # ty: ignore[invalid-method-override]
        self, image: np.ndarray, centre: np.ndarray, size: np.ndarray
    ) -> mx.array:
        """`[P, 3, 448, 448]` in 0..1, black outside the image."""
        return crop(image, centre, size, self.ctx.params.size, replicate=False)

    def join(self, crops: list[mx.array]) -> mx.array:
        """The crops of several images as one batch."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        return mx.concatenate(crops)

    def people(  # ty: ignore[invalid-method-override]
        self, crops: mx.array, centre: np.ndarray, size: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Landmarks in input pixels; scores `1 / (1 + standard deviation)` as upstream's box confidence."""
        side = self.ctx.params.size
        out = self.net(crops)
        x, a = out[..., :2], np.abs(out[..., :2])
        inside = np.where(a <= 1, x, np.sign(x) / (2 - np.minimum(a, np.float32(2 - 1e-7))))  # `model._inside`
        pixels = (inside + 1) * np.float32(0.5 * (side - 1))
        sigma = np.exp(0.5 * out[..., 2]) * np.float32(SIGMA)
        points = pixels * (size / np.float32(side))[:, None] + (centre - size / 2)[:, None]
        return {
            "keypoints": points.astype(np.float32),
            "keypoint_scores": 1 / (1 + sigma),
            "scores": 1 / (1 + sigma.mean(1)),
        }

    def locate(self, image: np.ndarray) -> np.ndarray:
        """The box `[1, 4]` of the face in an image `[1, 3, H, W]`, or `[0, 4]`: `model.Portable.locate`."""
        height, width = image.shape[-2:]
        centre = np.array([[width / 2, height / 2]], np.float32)
        size = np.full((1, 2), max(height, width), np.float32)
        last = None
        for _ in range(PASSES):
            points = self.people(self.crops(image, centre, size), centre, size)["keypoints"][0]
            box = next_box(points, height, width)
            if box is None:
                return np.zeros((0, 4), np.float32)
            settled = last is not None and iou(last, box) >= SETTLED
            last = box
            if settled:
                break
            centre, size = regions(np.array([box], np.float32))
        return np.array([last], np.float32)


RUNNERS = {"portable_mlx": MlxPortable}
