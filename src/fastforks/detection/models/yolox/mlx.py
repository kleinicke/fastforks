"""YOLOX on Apple MLX: NumPy in and out, no torch on a warm conversion cache.

An array runner (`Runner.arrays = "numpy"`): the network (`mlx_net`) is read from the conversion cache
(`mlx_port.recorded`; the first load of a variant converts the checkpoint, which imports torch). The canvas (OpenCV's
8-bit linear resize, `_cv2_host`), the box decoding, the score threshold and the class-wise NMS run in NumPy.
`model.py` keeps the torch runners.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks.detection._cv2_host import cv2_linear_host
from fastforks.detection._nms_host import batched_nms
from fastforks.detection._runner import Runner

from .params import PAD, STRIDES, Params, fit

if TYPE_CHECKING:
    from fastforks.detection._runner import Context

__all__ = ["RUNNERS", "MlxPortable"]


def canvas(image: np.ndarray, size: int) -> tuple[np.ndarray, float]:
    """`[B, 3, H, W]` RGB uint8 (0..255) or float in [0, 1] -> the padded `[B, 3, size, size]` canvas, resize factor."""
    h, w = image.shape[-2:]
    nh, nw = fit(h, w, size)
    x = np.full((image.shape[0], 3, size, size), PAD, np.float32)
    x[..., :nh, :nw] = cv2_linear_host(image, nh, nw, 1.0 if image.dtype == np.uint8 else 255.0)
    return x, min(size / h, size / w)


def cells(size: int) -> tuple[np.ndarray, np.ndarray]:
    """The cells' grid positions `[N, 2]` (x, y; in cells) and strides `[N]` of a `size x size` input."""
    grid, strides = [], []
    for s in STRIDES:
        ys, xs = np.meshgrid(
            np.arange(size // s, dtype=np.float32), np.arange(size // s, dtype=np.float32), indexing="ij"
        )
        grid.append(np.stack((xs.reshape(-1), ys.reshape(-1)), -1))
        strides.append(np.full(grid[-1].shape[0], float(s), np.float32))
    return np.concatenate(grid), np.concatenate(strides)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return (1 / (1 + np.exp(-x))).astype(np.float32)


def heads(maps: tuple[np.ndarray, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Box distances plus objectness logit `[B, N, 5]` and class logits `[B, N, classes]` of NHWC head maps."""
    b = maps[0].shape[0]
    return (
        np.concatenate([m.reshape(b, -1, m.shape[-1]) for m in maps[0::2]], 1),
        np.concatenate([m.reshape(b, -1, m.shape[-1]) for m in maps[1::2]], 1),
    )


def boxes_of(box: np.ndarray, grid: np.ndarray, strides: np.ndarray) -> np.ndarray:
    """float32 boxes `[n, 4]` (x0, y0, x1, y1; not clamped) of `n` cells' head rows `[n, 5]`, positions, strides."""
    box = box.astype(np.float32)
    s = strides[:, None]
    centre, half = (box[..., :2] + grid) * s, np.exp(box[..., 2:4]) * s / 2
    return np.concatenate((centre - half, centre + half), -1)


class MlxPortable(Runner):
    """Apple MLX: the network written in MLX operations (`mlx_net`), one network call per batch."""

    arrays = "numpy"
    dtypes = ("float32", "float16")
    uint8_input = True
    batch = None
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
        super().__init__(ctx)
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx
        from fastforks.shared.cspnext import mlx_net as csp  # noqa: PLC0415

        from . import mlx_net  # noqa: PLC0415

        self.graph = "kernels" if ctx.mode == "kernels" else "portable"

        def make(net: Any) -> Any:  # noqa: ANN401 - the torch network or its skeleton
            with csp.run_dtype_silu():  # as the exported network: the float32 one drifts yolox-m / -s float16 (csp)
                return mlx_net.MlxYOLOX(net, ctx.dtype, self.graph)

        def real() -> Any:  # noqa: ANN401
            import torch  # noqa: PLC0415 - a cache miss only

            from .model import _network  # noqa: PLC0415

            return _network(dataclasses.replace(ctx, dtype="float32", device=torch.device("cpu")))

        def skeleton() -> Any:  # noqa: ANN401
            from .net import YOLOX  # noqa: PLC0415 - torch: a miss only

            return YOLOX(ctx.params)

        self.mlx = mlx_port.recorded(ctx, mlx_net.LAYOUT, make, real=real, skeleton=skeleton, sources=mlx_net.SOURCES)
        self.grid = cells(ctx.params.size)

    def detect_batch(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self, images: np.ndarray, score_threshold: float
    ) -> list[dict[str, np.ndarray]]:
        """The detections of each image of `[B, 3, H, W]`, in input pixels."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared.cspnext import mlx_net as csp  # noqa: PLC0415

        p: Params = self.ctx.params
        x, r = canvas(images, p.size)
        csp.options(self.graph, gemm1x1=False)
        maps = self.mlx(mx.array(np.ascontiguousarray(x.transpose(0, 2, 3, 1))))
        mx.eval(*maps)
        box, logits = heads(tuple(np.array(m, copy=False) for m in maps))
        grid, strides = self.grid
        thr = float(score_threshold)
        # objectness and class probability are both at most 1, so a score reaches the threshold only if each does:
        # the cells whose objectness logit is just below `floor` stay out, the exact test on the float32 sigmoids
        # follows for the rest (the same scores as the sigmoid of every logit)
        floor = np.float32(np.log(thr / (1 - thr)) - 1e-3) if 0 < thr < 1 else None
        out = []
        for i in range(len(box)):
            obj = box[i][:, 4].astype(np.float32)
            cand = np.flatnonzero(obj >= floor) if floor is not None else np.arange(len(obj))
            cls = _sigmoid(logits[i][cand].astype(np.float32))
            label, conf = cls.argmax(-1), cls.max(-1)
            score = _sigmoid(obj[cand]) * conf
            keep = score >= score_threshold
            cell, s, lb = cand[keep], score[keep], label[keep].astype(np.int64)
            b = boxes_of(box[i][cell], grid[cell], strides[cell]) / np.float32(r)
            if len(b):
                keep = batched_nms(b, s, lb, p.nms_iou)[: p.max_detections]
                b, s, lb = b[keep], s[keep], lb[keep]
            out.append({"boxes": b, "scores": s, "labels": lb})
        return out

    def __call__(  # ty: ignore[invalid-method-override]
        self, image: np.ndarray, score_threshold: float
    ) -> dict[str, np.ndarray]:
        """Every detection above the threshold, in input pixels."""
        return self.detect_batch(image, score_threshold)[0]


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxPortable}
