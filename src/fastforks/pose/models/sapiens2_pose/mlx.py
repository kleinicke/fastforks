"""Sapiens2 pose on Apple MLX: NumPy in and out, no torch on a warm conversion cache.

An array runner (`Runner.arrays = "numpy"`): the UDP crops (`shared.topdown.host.udp_crop`), the heatmap decoding (a
float32 Gaussian blur, DARK refinement) and the mapping back to the image run in NumPy, the network is `mlx_net` read
from the conversion cache (`mlx_port.recorded`: the first load of a variant converts the checkpoint, which imports
torch). `model.py` keeps the torch runners.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks.pose._runner import HostTopDown
from fastforks.shared.topdown import FLIP, MEAN, STD
from fastforks.shared.topdown import host as topdown

from .params import BLUR, CHUNK, CLIP, PATCH, STRIDE, Params

if TYPE_CHECKING:
    from fastforks.pose._runner import Context

__all__ = ["RUNNERS", "MlxPortable", "decode"]

_MLX_CACHE_MB = 1024  # fixed: MLX buffer cache; the decoder's large maps are reused, not allocated zeroed per call


@functools.cache
def _gauss() -> np.ndarray:
    """cv2.getGaussianKernel(11, 2.0, CV_32F): float64 weights, normalised, rounded to float32."""
    r, sigma = BLUR // 2, 0.3 * ((BLUR - 1) * 0.5 - 1) + 0.8
    g = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    return (g / g.sum()).astype(np.float32)


def _blur(hm: np.ndarray) -> np.ndarray:
    """The separable blur of the last two axes with zero padding (rows, then columns, as OpenCV)."""
    r, g = BLUR // 2, _gauss()
    for axis in (-1, -2):
        pad = [(0, 0)] * hm.ndim
        pad[axis] = (r, r)
        x = np.lib.stride_tricks.sliding_window_view(np.pad(hm, pad), BLUR, axis=axis)
        hm = (x * g).sum(-1, dtype=np.float32)
    return hm


def decode(hm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(crop coordinates `[P, K, 2]` x, y in heatmap pixels, scores `[P, K]`) of float32 heatmaps `[P, K, h, w]`."""
    p, k, h, w = hm.shape
    flat = hm.reshape(p, k, -1)
    idx = flat.argmax(-1)
    score = np.take_along_axis(flat, idx[..., None], -1)[..., 0]
    x, y = idx % w, idx // w
    b = _blur(hm).reshape(p, k, -1)
    b = np.log((b * (score / b.max(-1))[..., None]).clip(*CLIP))

    def at(dx: int, dy: int) -> np.ndarray:
        """Log-heatmap at the maximum + (dx, dy), edge-padded."""
        i = (np.clip(y + dy, 0, h - 1) * w + np.clip(x + dx, 0, w - 1))[..., None]
        return np.take_along_axis(b, i, -1)[..., 0]

    i, xp, xm, yp, ym = at(0, 0), at(1, 0), at(-1, 0), at(0, 1), at(0, -1)
    dx, dy = 0.5 * (xp - xm), 0.5 * (yp - ym)
    dxx, dyy = xp - 2 * i + xm, yp - 2 * i + ym
    dxy = 0.5 * (at(1, 1) - xp - yp + i + i - xm - ym + at(-1, -1))
    ox, oy = topdown.dark_step(dx, dy, dxx, dyy, dxy)
    return np.stack([x - ox, y - oy], -1).astype(np.float32), score


class MlxPortable(HostTopDown):
    """Apple MLX: the network written in MLX operations (float32 or float16 trunk, float32 heatmaps)."""

    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
        super().__init__(ctx)
        from fastforks._core.mlx import request_cache  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415

        a: Params = ctx.params
        self.height, self.width = a.grid[0] * PATCH, a.grid[1] * PATCH
        self.mean = np.array(MEAN, np.float32).reshape(1, 3, 1, 1)
        self.std = np.array(STD, np.float32).reshape(1, 3, 1, 1)
        self.flip = np.array(FLIP[ctx.variant.output_info["label_set"]])
        # heatmap steps across the crop (UDP: n - 1 between the first and the last pixel)
        self.steps = np.array([self.width // STRIDE - 1, self.height // STRIDE - 1], np.float32)
        self.net = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda net: mlx_net.Network(net, ctx.dtype, a.grid),
            real=lambda: self.real(ctx),
            skeleton=lambda: self.skeleton(ctx),
            sources=mlx_net.SOURCES,
        )
        request_cache(self, _MLX_CACHE_MB)

    def real(self, ctx: Context) -> Any:  # noqa: ANN401 - a torch module
        """The PyTorch network with the checkpoint loaded: float32, CPU."""
        from .model import _load  # noqa: PLC0415 - torch

        return _load(ctx)

    def skeleton(self, ctx: Context) -> Any:  # noqa: ANN401 - a torch module
        """The same network without weights."""
        from .net import Sapiens2Pose  # noqa: PLC0415 - torch

        return Sapiens2Pose(ctx.params)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """float32 heatmaps `[P, K, h / 4, w / 4]` of normalised crops `[P, 3, h, w]`."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        hm = self.net(mx.array(np.ascontiguousarray(x))).astype(mx.float32)
        return np.array(hm, copy=False).transpose(0, 3, 1, 2)

    def heatmaps(self, crops: np.ndarray) -> np.ndarray:
        """float32 heatmaps of crops `[P, 3, h, w]` in 0..255 (flip test: averaged with the mirrored crop's)."""
        x = (crops.astype(np.float32) - self.mean) / self.std
        hm = self.forward(x)
        if self.ctx.params.flip_test:
            hm = (hm + self.forward(np.ascontiguousarray(x[..., ::-1]))[..., ::-1][:, self.flip]) * 0.5
        return hm

    def regions(self, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # ty: ignore[invalid-method-override]
        """Crop centres and sizes of the person boxes."""
        return topdown.crop_boxes(boxes, self.height, self.width)

    def crops(  # ty: ignore[invalid-method-override]
        self, image: np.ndarray, centre: np.ndarray, size: np.ndarray
    ) -> np.ndarray:
        """UDP crops in 0..255 at the network size."""
        return topdown.udp_crop(image, centre, size, self.height, self.width)

    def people(  # ty: ignore[invalid-method-override]
        self, crops: np.ndarray, centre: np.ndarray, size: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Heatmaps and decoding `CHUNK` people at a time, mapped back to the input."""
        parts = [decode(self.heatmaps(crops[i : i + CHUNK])) for i in range(0, len(crops), CHUNK)]
        coords, score = np.concatenate([q[0] for q in parts]), np.concatenate([q[1] for q in parts])
        kp = coords / self.steps * size[:, None] + (centre - size * 0.5)[:, None]
        return {"keypoints": kp.astype(np.float32), "keypoint_scores": score, "scores": score.mean(1)}


RUNNERS = {"portable_mlx": MlxPortable}
