"""RTMDet on Apple MLX: NumPy in and out, no torch on a warm conversion cache.

An array runner (`Runner.arrays = "numpy"`): the network (`mlx_net`) is read from the conversion cache
(`mlx_port.recorded`; the first load of a variant converts the checkpoint, which imports torch). The canvas (OpenCV's
8-bit linear resize, `_cv2_host`), the normalisation, the box decoding, the candidates and the class-wise NMS run in
NumPy, as `model.Portable` does in torch. `model.py` keeps the torch runners.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks.detection._cv2_host import cv2_linear_host
from fastforks.detection._nms_host import batched_nms
from fastforks.detection._runner import Runner

from .params import MEAN, PAD, STD, STRIDES, Params, fit

if TYPE_CHECKING:
    from fastforks.detection._runner import Context

__all__ = ["RUNNERS", "MlxPortable"]


def canvas(image: np.ndarray, size: int) -> tuple[np.ndarray, tuple[float, float]]:
    """`[B, 3, H, W]` RGB uint8 or float in [0, 1] -> the padded uint8 `[B, 3, size, size]` canvas, (x, y) factors."""
    h, w = image.shape[-2:]
    nh, nw = fit(h, w, size)
    x = np.full((image.shape[0], 3, size, size), int(PAD), np.uint8)
    x[..., :nh, :nw] = cv2_linear_host(image, nh, nw, 1.0 if image.dtype == np.uint8 else 255.0)
    return x, (nw / w, nh / h)


def points(size: int) -> tuple[np.ndarray, np.ndarray]:
    """The cells' points `[N, 2]` (x, y; network pixels) and strides `[N]`, level by level (corner of each cell)."""
    pts, strides = [], []
    for s in STRIDES:
        axis = np.arange(size // s, dtype=np.float32) * s
        ys, xs = np.meshgrid(axis, axis, indexing="ij")
        pts.append(np.stack((xs.reshape(-1), ys.reshape(-1)), -1))
        strides.append(np.full(pts[-1].shape[0], float(s), np.float32))
    return np.concatenate(pts), np.concatenate(strides)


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

        from . import mlx_net  # noqa: PLC0415

        def real() -> Any:  # noqa: ANN401
            import torch  # noqa: PLC0415 - a cache miss only

            from .model import _network  # noqa: PLC0415

            return _network(dataclasses.replace(ctx, dtype="float32", device=torch.device("cpu")))

        def skeleton() -> Any:  # noqa: ANN401
            from .net import RTMDet  # noqa: PLC0415 - torch: a miss only

            return RTMDet(ctx.params)

        self.mlx = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda net: mlx_net.MlxRTMDet(net, ctx.dtype),
            real=real,
            skeleton=skeleton,
            sources=mlx_net.SOURCES,
        )
        p: Params = ctx.params
        self.mean = np.array(MEAN, np.float32)
        self.std = np.array(STD, np.float32)
        self.grid = points(p.size)
        cells = [(p.size // s) ** 2 for s in STRIDES]
        self.levels = [(sum(cells[:i]), sum(cells[: i + 1])) for i in range(len(cells))]

    def _decode(self, maps: tuple[np.ndarray, ...]) -> tuple[np.ndarray, np.ndarray]:
        """Class logits `[B, N, classes]` and box distances `[B, N, 4]` (left, top, right, bottom; network pixels)."""
        b = maps[0].shape[0]
        logits = np.concatenate([m.reshape(b, -1, m.shape[-1]) for m in maps[0::2]], 1)
        return logits, np.concatenate([m.reshape(b, -1, m.shape[-1]) for m in maps[1::2]], 1)

    def _boxes(self, dist: np.ndarray, cell: np.ndarray) -> np.ndarray:
        """Boxes `[n, 4]` (x0, y0, x1, y1; network pixels, not clamped) of the cells `cell` of one image's distances."""
        pts, strides = self.grid
        dist = dist[cell]
        dist = (np.exp(dist) if self.ctx.params.exp_on_reg else dist) * strides[cell, None]
        return np.concatenate((pts[cell] - dist[..., :2], pts[cell] + dist[..., 2:]), -1)

    def detect_batch(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self, images: np.ndarray, score_threshold: float
    ) -> list[dict[str, np.ndarray]]:
        """The detections of each image of `[B, 3, H, W]`, in input pixels."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        p: Params = self.ctx.params
        x, (sx, sy) = canvas(images, p.size)
        x = (x.transpose(0, 2, 3, 1).astype(np.float32) - self.mean) / self.std
        maps = self.mlx(mx.array(np.ascontiguousarray(x)))
        mx.eval(*maps)
        logits, dist = self._decode(tuple(np.array(m, copy=False) for m in maps))
        factors = np.array([sx, sy, sx, sy], np.float32)
        thr = float(score_threshold)
        floor = np.float32(np.log(thr / (1 - thr)) - 1e-3) if 0 < thr < 1 else None  # sigmoid(floor) < thr, by far
        out = []
        for i in range(len(logits)):
            # the sigmoid only where it can reach the threshold: a logit just below `floor` stays out, the exact test
            # on the float32 sigmoid follows (the same scores as the sigmoid of every logit)
            flat = logits[i].reshape(-1)
            cand = np.flatnonzero(flat >= floor) if floor is not None else np.arange(flat.size)
            score = (1 / (1 + np.exp(-flat[cand]))).astype(np.float32)
            keep = score >= score_threshold
            cand, score = cand[keep], score[keep]
            cell, label = np.divmod(cand, logits.shape[-1])
            if len(cell) > p.nms_pre:  # only then can a level hold more than `nms_pre`
                parts = []
                for lo, hi in self.levels:
                    m = np.flatnonzero((cell >= lo) & (cell < hi))
                    if len(m) > p.nms_pre:
                        m = m[np.argsort(-score[m], kind="stable")[: p.nms_pre]]
                    parts.append(m)
                sel = np.concatenate(parts)
                cell, label, score = cell[sel], label[sel], score[sel]
            b = np.clip(self._boxes(dist[i], cell), 0, p.size) / factors
            ok = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])
            b, label, score = b[ok], label[ok].astype(np.int64), score[ok]
            if len(b):
                keep = batched_nms(b, score, label, p.nms_iou)[: p.max_detections]
                b, label, score = b[keep], label[keep], score[keep]
            out.append({"boxes": b.astype(np.float32), "scores": score, "labels": label})
        return out

    def __call__(  # ty: ignore[invalid-method-override]
        self, image: np.ndarray, score_threshold: float
    ) -> dict[str, np.ndarray]:
        """The reference's test pipeline and box postprocessing on one image."""
        return self.detect_batch(image, score_threshold)[0]


RUNNERS = {"portable_mlx": MlxPortable}
