"""Sapiens2 pose on Apple MLX: NumPy in and out, no torch on a warm conversion cache.

An array runner (`Runner.arrays = "numpy"`): the UDP crops' gathers (`shared.topdown.host.udp_crop_mlx`) and the
heatmaps' argmax and Gaussian blur (`decode_mlx`) run on the GPU, the crop coordinates, the DARK step and the mapping
back to the image in NumPy. The network is `mlx_net` read from the conversion cache (`mlx_port.recorded`: the first
load of a variant converts the checkpoint, which imports torch). `model.py` keeps the torch runners; `decode` here is
the NumPy reference of `decode_mlx`.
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
    from fastforks._core.mlx import mx
    from fastforks.pose._runner import Context

__all__ = ["RUNNERS", "MlxPortable", "decode", "decode_mlx"]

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


_POINTS = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1))  # (dx, dy) of the values DARK reads


def decode(hm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(crop coordinates `[P, K, 2]` x, y in heatmap pixels, scores `[P, K]`) of float32 heatmaps `[P, K, h, w]`."""
    p, k, h, w = hm.shape
    flat = hm.reshape(p, k, -1)
    idx = flat.argmax(-1)
    score = np.take_along_axis(flat, idx[..., None], -1)[..., 0]
    b = _blur(hm).reshape(p, k, -1)
    x, y = idx % w, idx // w
    at = [np.clip(y + dy, 0, h - 1) * w + np.clip(x + dx, 0, w - 1) for dx, dy in _POINTS]
    return _refine(np.take_along_axis(b, np.stack(at, -1), -1), b.max(-1), score, x, y)


def _refine(
    near: np.ndarray, peak: np.ndarray, score: np.ndarray, x: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """DARK-UDP's step from the blurred values `near` `[P, K, 7]` at `_POINTS` around the maximum (edge-padded).

    `peak` `[P, K]` is the blurred map's maximum: the values are rescaled to the old maximum, clipped and logged.
    """
    v = np.log((near * (score / peak)[..., None]).clip(*CLIP))
    i, xp, xm, yp, ym, pp, mm = (v[..., n] for n in range(len(_POINTS)))
    dx, dy = 0.5 * (xp - xm), 0.5 * (yp - ym)
    dxx, dyy = xp - 2 * i + xm, yp - 2 * i + ym
    dxy = 0.5 * (pp - xp - yp + i + i - xm - ym + mm)
    ox, oy = topdown.dark_step(dx, dy, dxx, dyy, dxy)
    return np.stack([x - ox, y - oy], -1).astype(np.float32), score


@functools.cache
def _blur_kernel() -> Any:  # noqa: ANN401 - an MLX kernel
    """One axis of `_blur` on a channels-last map: `BLUR` taps `STRIDE_` elements apart along an axis of `N`."""
    from fastforks._core.mlx import metal_kernel  # noqa: PLC0415 - imports mlx

    return metal_kernel(
        name="sapiens_pose_blur",
        input_names=["x", "g"],
        output_names=["out"],
        source="""
            uint i = thread_position_in_grid.x;
            int pos = int((i / uint(STRIDE_)) % uint(N));
            float acc = 0.0f;
            for (int t = max(0, R - pos); t < min(2 * R + 1, N + R - pos); ++t) {
                acc += x[int(i) + (t - R) * STRIDE_] * g[t];
            }
            out[i] = acc;
        """,
    )


def decode_mlx(hm: mx.array) -> tuple[np.ndarray, np.ndarray]:
    """`decode` of channels-last float32 MLX heatmaps `[P, h, w, K]`: argmax and blur on the GPU, one person at a time.

    (NumPy blurs 308 maps of 256 x 192 per person: 0.5 s each.) Only the values DARK reads come to the host.
    """
    from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

    p, h, w, k = hm.shape
    g = mx.array(_gauss())
    parts = []
    for n in range(p):
        m = mx.contiguous(hm[n])
        flat = m.reshape(h * w, k)
        idx = mx.argmax(flat, axis=0).astype(mx.int32)
        score = mx.max(flat, axis=0)
        b = m
        for length, stride in ((w, k), (h, w * k)):  # rows, then columns (as OpenCV)
            b = _blur_kernel()(
                inputs=[b, g], template=[("N", length), ("STRIDE_", stride), ("R", BLUR // 2)],
                grid=(b.size, 1, 1), threadgroup=(256, 1, 1), output_shapes=[b.shape], output_dtypes=[mx.float32],
            )[0]  # fmt: skip
        b = b.reshape(h * w, k)
        x, y = idx % w, idx // w
        at = mx.stack([mx.clip(y + dy, 0, h - 1) * w + mx.clip(x + dx, 0, w - 1) for dx, dy in _POINTS])
        out = (mx.take_along_axis(b, at, axis=0).T, mx.max(b, axis=0), score, x, y)
        mx.eval(*out)
        parts.append([np.array(a) for a in out])
    return _refine(*(np.stack(c) for c in zip(*parts, strict=True)))


class MlxPortable(HostTopDown):
    """Apple MLX: the network written in MLX operations (float32 or float16 trunk, float32 heatmaps)."""

    uint8_input = True  # the crops read the 8-bit levels: uint8 images need no float32 copy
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

    def forward(self, x: np.ndarray) -> mx.array:
        """float32 MLX heatmaps `[P, h / 4, w / 4, K]` of normalised crops `[P, 3, h, w]`."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        return self.net(mx.array(np.ascontiguousarray(x))).astype(mx.float32)

    def heatmaps(self, crops: np.ndarray) -> mx.array:
        """`forward` of crops `[P, 3, h, w]` in 0..255 (flip test: averaged with the mirrored crop's)."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        x = (crops.astype(np.float32) - self.mean) / self.std
        hm = self.forward(x)
        mx.eval(hm)
        if self.ctx.params.flip_test:
            mirrored = self.forward(np.ascontiguousarray(x[..., ::-1]))
            hm = (hm + mirrored[:, :, ::-1][..., mx.array(self.flip)]) * 0.5
        return hm

    def regions(self, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # ty: ignore[invalid-method-override]
        """Crop centres and sizes of the person boxes."""
        return topdown.crop_boxes(boxes, self.height, self.width)

    def crops(  # ty: ignore[invalid-method-override]
        self, image: np.ndarray, centre: np.ndarray, size: np.ndarray
    ) -> np.ndarray:
        """UDP crops in 0..255 at the network size."""
        return topdown.udp_crop_mlx(image, centre, size, self.height, self.width)

    def people(  # ty: ignore[invalid-method-override]
        self, crops: np.ndarray, centre: np.ndarray, size: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Heatmaps and decoding `CHUNK` people at a time, mapped back to the input."""
        parts = [decode_mlx(self.heatmaps(crops[i : i + CHUNK])) for i in range(0, len(crops), CHUNK)]
        coords, score = np.concatenate([q[0] for q in parts]), np.concatenate([q[1] for q in parts])
        kp = coords / self.steps * size[:, None] + (centre - size * 0.5)[:, None]
        return {"keypoints": kp.astype(np.float32), "keypoint_scores": score, "scores": score.mean(1)}


RUNNERS = {"portable_mlx": MlxPortable}
