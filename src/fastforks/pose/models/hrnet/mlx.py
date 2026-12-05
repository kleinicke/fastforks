"""HRNet on Apple MLX: NumPy in and out, no torch on a warm conversion cache.

An array runner (`Runner.arrays = "numpy"`): the crops (`shared.topdown.host`), the heatmap decoding and the mapping
back to the image run in NumPy, the network is `mlx_net` read from the conversion cache (`mlx_port.recorded`: the
first load of a variant converts the checkpoint, which imports torch). `model.py` keeps the torch runners.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks.pose._runner import HostTopDown
from fastforks.shared.topdown import FLIP, MEAN, STD
from fastforks.shared.topdown import host as topdown

from .params import REFINE, STRIDE, Params

if TYPE_CHECKING:
    from fastforks.pose._runner import Context

__all__ = ["RUNNERS", "MlxPortable", "decode"]


def decode(hm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(crop coordinates `[P, K, 2]` x, y in input pixels, scores `[P, K]`) of float32 heatmaps `[P, K, H, W]`."""
    h, w = hm.shape[-2:]
    flat = hm.reshape(*hm.shape[:2], -1)
    idx = flat.argmax(-1)[..., None]
    score = np.take_along_axis(flat, idx, -1)
    x, y = idx % w, idx // w

    def step(d: int, inside: np.ndarray) -> np.ndarray:
        """Sign of the heatmap difference between the neighbours `d` entries after and before the maximum."""
        ahead = np.take_along_axis(flat, np.minimum(idx + d, h * w - 1), -1)
        behind = np.take_along_axis(flat, np.maximum(idx - d, 0), -1)
        return np.sign(ahead - behind) * inside

    dx = step(1, (x > 1) & (x < w - 1) & (y > 0))
    dy = step(w, (y > 1) & (y < h - 1) & (x > 0))
    coords = np.concatenate([x + dx * REFINE, y + dy * REFINE], -1).astype(np.float32) * STRIDE
    return coords, score[..., 0]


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

        a: Params = ctx.params
        self.mlx = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda net: mlx_net.network(net, ctx.dtype),
            real=lambda: self.real(ctx),
            skeleton=lambda: self.skeleton(ctx),
            sources=mlx_net.SOURCES,
        )
        self.mean = np.array(MEAN, np.float32).reshape(1, 3, 1, 1)
        self.std = np.array(STD, np.float32).reshape(1, 3, 1, 1)
        self.flip = np.array(FLIP[ctx.variant.output_info["label_set"]])
        self.net_size = np.array([a.width, a.height], np.float32)

    def real(self, ctx: Context) -> Any:  # noqa: ANN401 - a torch module
        """The PyTorch network with the checkpoint loaded (BatchNorm folded): float32, CPU."""
        from .model import _network  # noqa: PLC0415 - torch

        return _network(ctx)

    def skeleton(self, ctx: Context) -> Any:  # noqa: ANN401 - a torch module
        """The same network without weights."""
        from .net import HRNet  # noqa: PLC0415 - torch

        return HRNet(ctx.params)

    def heatmaps(self, crops: np.ndarray) -> np.ndarray:
        """float32 heatmaps `[P, K, h / 4, w / 4]` of crops `[P, 3, h, w]` in 0..255."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        x = (crops.astype(np.float32) - self.mean) / self.std
        p = x.shape[0]
        flip = self.ctx.params.flip_test
        if flip:
            x = np.concatenate([x, x[..., ::-1]])
        hm = np.array(self.mlx(mx.array(np.ascontiguousarray(x))), copy=False)
        if not flip:
            return hm
        back = hm[p:][..., ::-1][:, self.flip]
        back = np.concatenate([back[..., :1], back[..., :-1]], -1)  # one column to the right, the first one kept
        return (hm[:p] + back) * 0.5

    def regions(self, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # ty: ignore[invalid-method-override]
        """Crop centres and sizes of the person boxes."""
        return topdown.crop_boxes(boxes, self.ctx.params.height, self.ctx.params.width)

    def crops(  # ty: ignore[invalid-method-override]
        self, image: np.ndarray, centre: np.ndarray, size: np.ndarray
    ) -> np.ndarray:
        """Crops in 0..255 at the network size."""
        return topdown.crop_mlx(image, centre, size, self.ctx.params.height, self.ctx.params.width)

    def people(  # ty: ignore[invalid-method-override]
        self, crops: np.ndarray, centre: np.ndarray, size: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Heatmap decoding, mapped back to the input."""
        coords, score = decode(self.heatmaps(crops))
        kp = coords * (size / self.net_size)[:, None] + (centre - size * 0.5)[:, None]
        return {"keypoints": kp.astype(np.float32), "keypoint_scores": score, "scores": score.mean(1)}


RUNNERS = {"portable_mlx": MlxPortable}
