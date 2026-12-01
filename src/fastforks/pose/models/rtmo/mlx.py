"""RTMO on Apple MLX: NumPy in and out, no torch on a warm conversion cache.

An array runner (`Runner.arrays = "numpy"`): the letterbox (OpenCV's fixed-point bilinear warp), the cell decoding, the
greedy NMS and the mapping back to the image run in NumPy (as `model.letterbox` / `Portable.people`); the network and
the DCC (the kept people's keypoints) are `mlx_net` read from the conversion cache (`mlx_port.recorded`: the first
load of a variant converts the checkpoint, which imports torch). `model.py` keeps the torch runners.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np

from fastforks.pose._host import nms
from fastforks.pose._runner import Runner

from .params import AB_BITS, IOU_EPS, PAD, PADDING, STRIDES, WARP_BITS, Params

if TYPE_CHECKING:
    from fastforks.pose._runner import Context

__all__ = ["RUNNERS", "MlxPortable"]


def _to_warp(q: np.ndarray) -> np.ndarray:
    """1/1024 px integers as OpenCV `warpAffine` rounds them to 1/32 px."""
    shift = 1 << (AB_BITS - WARP_BITS)
    return np.floor((q + shift // 2) / shift) / (1 << WARP_BITS)


def letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, float]:
    """(`[1, 3, size, size]` in 0..255 (integers), scale `r`) of `image` `[1, 3, H, W]` in [0, 1] (see `model`)."""
    ih, iw = image.shape[-2:]
    r = min(size / iw, size / ih)
    one = float(1 << AB_BITS)
    i = np.arange(size, dtype=np.float64)  # the reference's double arithmetic
    x = _to_warp(round((iw / 2 - size / (2 * r)) * one) + np.round(i / r * one))
    y = _to_warp(np.round((ih / 2 - size / (2 * r) + i / r) * one))
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = (x - x0).astype(np.float32), (y - y0).astype(np.float32)
    # one border pixel of the fill value around the image: every tap outside reads it
    src = np.pad(np.round(image[0].astype(np.float32) * 255), ((0, 0), (1, 1), (1, 1)), constant_values=PAD)
    xi, xj = (np.clip(t, -1, iw).astype(np.intp) + 1 for t in (x0, x0 + 1))
    yi, yj = (np.clip(t, -1, ih).astype(np.intp) + 1 for t in (y0, y0 + 1))
    # weights are multiples of 1/32: both blends are exact in float32, as OpenCV's integers
    rows = src[:, yi] * (1 - fy)[:, None] + src[:, yj] * fy[:, None]
    out = rows[:, :, xi] * (1 - fx) + rows[:, :, xj] * fx
    return np.floor(out + 0.5)[None].astype(np.float32), r


def priors(size: int) -> tuple[np.ndarray, np.ndarray]:
    """(cell centres `[N, 2]` x, y in network input pixels, strides `[N]`), the maps row by row, stride 16 first."""
    points, strides = [], []
    for s in STRIDES:
        c = np.arange(size // s, dtype=np.float32) * s + np.float32((s - 1) / 2)
        points.append(np.stack(np.meshgrid(c, c), -1).reshape(-1, 2))  # x varies fastest
        strides.append(np.full(len(c) ** 2, s, np.float32))
    return np.concatenate(points), np.concatenate(strides)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


class MlxPortable(Runner):
    """Apple MLX: the network written in MLX operations (`mlx_net`), one image per call."""

    dtypes = ("float32", "float16")
    Params = Params
    arrays = "numpy"
    needs_boxes: ClassVar[bool] = False
    batch = 1
    CACHE_MB: ClassVar[dict[str, int]] = {}  # the buffer cache this mode asks for, by variant ('*': all)

    def __init__(self, ctx: Context) -> None:
        """The MLX network and DCC from the conversion cache (the first load converts the checkpoint's weights)."""
        super().__init__(ctx)
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx
        from fastforks.shared.cspnext import mlx_net as csp  # noqa: PLC0415
        from fastforks.shared.mlx_dtype import run_dtype  # noqa: PLC0415

        from . import mlx_net  # noqa: PLC0415

        a: Params = ctx.params

        def build(pair: object) -> tuple[mlx_net.MlxRTMO, mlx_net.MlxDCC]:
            with csp.run_dtype_silu():  # as the exported network: the float32 one drifts rtmo-t float16 (see csp)
                return (
                    mlx_net.MlxRTMO(pair.net, run_dtype(ctx), a.size),  # ty: ignore[unresolved-attribute]
                    mlx_net.MlxDCC(pair.dcc),  # ty: ignore[unresolved-attribute]
                )

        self.mlx, self.dcc = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            build,
            real=lambda: self.real(ctx),
            skeleton=lambda: self.skeleton(ctx),
            sources=mlx_net.SOURCES,
        )
        self.prior, self.stride = priors(a.size)
        if mb := self.CACHE_MB.get(ctx.variant.id, self.CACHE_MB.get("*", 0)):  # held while this runner lives
            from fastforks._core.mlx import request_cache  # noqa: PLC0415 - MLX only

            request_cache(self, mb)

    def real(self, ctx: Context) -> object:
        """The PyTorch network and DCC with the checkpoint loaded (BatchNorm folded): float32, CPU."""
        from .model import extra  # noqa: PLC0415 - torch
        from .net import Pair, convert  # noqa: PLC0415

        return Pair(ctx.params, *convert(ctx.state_dict(key="state_dict", strip="", extra=extra()))).eval()

    def skeleton(self, ctx: Context) -> object:
        """The same modules without weights."""
        from .net import Pair  # noqa: PLC0415 - torch

        return Pair(ctx.params).eval()

    def dense(self, x: np.ndarray) -> tuple[np.ndarray, ...]:
        """float32 per-cell outputs (`net.Head.forward`) of the letterboxed image `[1, 3, S, S]` in 0..255."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared.cspnext import mlx_net as csp  # noqa: PLC0415

        from . import mlx_net  # noqa: PLC0415

        csp.options(mlx_net.GRAPH, half_wino_f32=True)  # rtmo-l keypoints p99 0.98 -> 0.31 px in float16
        out = self.mlx(mx.array(np.ascontiguousarray(x.transpose(0, 2, 3, 1), np.float32)))
        mx.eval(*out)
        return tuple(np.array(t, copy=False) for t in out)

    def keypoints(self, vec: np.ndarray, centre: np.ndarray, scale: np.ndarray, grid: np.ndarray) -> np.ndarray:
        """Keypoints `[P, K, 2]` of the kept people (`DCC.forward`)."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        out = self.dcc(*(mx.array(np.ascontiguousarray(t, np.float32)) for t in (vec, centre, scale, grid)))
        mx.eval(out)
        return np.array(out, copy=False)

    def people(self, dense: tuple[np.ndarray, ...], r: float, height: int, width: int) -> dict[str, np.ndarray]:
        """The people of one image from its per-cell outputs (`model` docstring)."""
        a: Params = self.ctx.params
        cls, box, vis, vec = (t[0] for t in dense)
        score = _sigmoid(cls)
        idx = np.nonzero(score > a.score_threshold)[0]
        idx = idx[np.argsort(-score[idx], kind="stable")]
        stride = self.stride[idx, None]
        xy = box[idx, :2] * stride + self.prior[idx]
        wh = np.exp(box[idx, 2:]) * stride
        boxes = np.concatenate([xy - wh / 2, xy + wh / 2], 1)
        keep = nms(boxes, a.nms_iou, IOU_EPS)
        idx, boxes = idx[keep], boxes[keep]
        offset = np.array([width, height], np.float32) / 2 - np.float32(a.size / (2 * r))
        if idx.size:
            centre = (boxes[:, :2] + boxes[:, 2:]) / 2
            kp = self.keypoints(vec[idx], centre, (boxes[:, 2:] - boxes[:, :2]) * PADDING, self.prior[idx])
        else:
            kp = np.zeros((0, a.keypoints, 2), np.float32)
        return {
            "keypoints": (kp / r + offset).astype(np.float32),
            "keypoint_scores": _sigmoid(vis[idx]).astype(np.float32),
            "scores": score[idx].astype(np.float32),
            "boxes": (np.clip(boxes, 0, a.size) / r + np.tile(offset, 2)).astype(np.float32),
        }

    def estimate_batch(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self, images: np.ndarray, boxes: list[np.ndarray]
    ) -> list[dict[str, np.ndarray]]:
        """The people of each image of `[B, 3, H, W]`: letterboxed, one network call each, decoded per image."""
        assert all(b is None for b in boxes)  # noqa: S101 - one-stage: the task API passes no boxes
        h, w = images.shape[-2:]
        out = []
        for i in range(images.shape[0]):
            x, r = letterbox(images[i : i + 1], self.ctx.params.size)
            out.append(self.people(self.dense(x), r, h, w))
        return out

    def __call__(  # ty: ignore[invalid-method-override]
        self, image: np.ndarray, boxes: np.ndarray | None
    ) -> dict[str, np.ndarray]:
        """The people in the image with their keypoints."""
        assert boxes is None  # noqa: S101 - the task API rejects boxes for one-stage families
        return self.estimate_batch(image, [None])[0]  # ty: ignore[invalid-argument-type]


RUNNERS = {"portable_mlx": MlxPortable}
