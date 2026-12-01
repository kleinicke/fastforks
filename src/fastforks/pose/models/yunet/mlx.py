"""YuNet on Apple MLX: NumPy in and out, no torch on a warm conversion cache.

An array runner (`Runner.arrays = "numpy"`): the BGR input and its padding, the decoding of every cell of the head maps
and the greedy NMS run in NumPy (as `model.decode` / `select`), the network is `mlx_net` read from the conversion cache
(`mlx_port.recorded`: the first load of a variant converts the checkpoint, which imports torch). `model.py` keeps the
torch runners.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np

from fastforks.pose._host import nms
from fastforks.pose._runner import Runner

from .params import DIVISOR, HEAD, LANDMARKS, STRIDES, Params

if TYPE_CHECKING:
    from fastforks.pose._runner import Context

__all__ = ["RUNNERS", "MlxPortable"]


def points(maps: tuple[np.ndarray, ...]) -> np.ndarray:
    """`[N, 3]` (x, y, stride) per cell, upstream `MlvlPointGenerator(offset=0)` order: level, row, column."""
    out = []
    for m, s in zip(maps, STRIDES, strict=True):
        h, w = m.shape[-2:]
        y, x = np.meshgrid(np.arange(h, dtype=np.float32) * s, np.arange(w, dtype=np.float32) * s, indexing="ij")
        out.append(np.stack([x, y, np.full_like(x, s)], -1).reshape(-1, 3))
    return np.concatenate(out)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def decode(maps: tuple[np.ndarray, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every cell of float32 head maps `[B, HEAD, h, w]` decoded: scores `[B, N]`, boxes `[B, N, 4]`, landmarks."""
    rows = np.concatenate([m.transpose(0, 2, 3, 1).reshape(m.shape[0], -1, HEAD) for m in maps], 1)
    score = _sigmoid(rows[..., 0]) * _sigmoid(rows[..., 1])
    pt = points(maps)
    xy, s = pt[:, :2], pt[:, 2:]
    centre, wh = rows[..., 2:4] * s + xy, np.exp(rows[..., 4:6]) * s
    boxes = np.concatenate([centre - wh / 2, centre + wh / 2], -1)
    kp = rows[..., 6:].reshape(*rows.shape[:2], LANDMARKS, 2) * s[:, None] + xy[:, None]
    return score, boxes, kp


def select(cells: tuple[np.ndarray, np.ndarray, np.ndarray], threshold: float, iou: float) -> dict[str, np.ndarray]:
    """The faces of one image from its decoded cells: threshold, best first, suppression."""
    score, boxes, kp = cells
    idx = np.nonzero(score >= threshold)[0]
    idx = idx[np.argsort(-score[idx], kind="stable")]
    keep = idx[nms(boxes[idx], iou)]
    sc = score[keep]
    return {
        "keypoints": kp[keep].astype(np.float32),
        "keypoint_scores": np.repeat(sc[:, None], LANDMARKS, 1).astype(np.float32),
        "scores": sc.astype(np.float32),
        "boxes": boxes[keep].astype(np.float32),
    }


class MlxPortable(Runner):
    """Apple MLX: the network written in MLX operations, one image per call."""

    dtypes = ("float32", "float16")
    Params = Params
    arrays = "numpy"
    needs_boxes: ClassVar[bool] = False
    batch = 1
    CACHE_MB: ClassVar[dict[str, int]] = {}  # the buffer cache this mode asks for, by variant ('*': all)

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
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
        if mb := self.CACHE_MB.get(ctx.variant.id, self.CACHE_MB.get("*", 0)):  # held while this runner lives
            from fastforks._core.mlx import request_cache  # noqa: PLC0415 - MLX only

            request_cache(self, mb)

    def real(self, ctx: Context) -> object:
        """The PyTorch network with the checkpoint loaded (heads merged): float32, CPU, BatchNorms unfolded."""
        from .net import YuNet, convert  # noqa: PLC0415 - torch

        net = YuNet(ctx.params)
        sd = ctx.state_dict()
        net.load_state_dict(convert(sd.get("state_dict", sd)))  # ty: ignore[invalid-argument-type]
        return net.eval()

    def skeleton(self, ctx: Context) -> object:
        """The same network without weights."""
        from .net import YuNet  # noqa: PLC0415 - torch

        return YuNet(ctx.params)

    def dense(self, image: np.ndarray) -> tuple[np.ndarray, ...]:
        """float32 head maps of `image` `[B, 3, H, W]` RGB in [0, 1] (BGR 0..255, padded to multiples of 32 here)."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        h, w = image.shape[-2:]
        x = np.pad(image[:, ::-1] * np.float32(255), ((0, 0), (0, 0), (0, -h % DIVISOR), (0, -w % DIVISOR)))
        return tuple(np.array(m, copy=False) for m in self.mlx(mx.array(np.ascontiguousarray(x, np.float32))))

    def estimate_batch(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self, images: np.ndarray, boxes: list[np.ndarray]
    ) -> list[dict[str, np.ndarray]]:
        """The faces of each image of `[B, 3, H, W]`."""
        assert all(b is None for b in boxes)  # noqa: S101 - one-stage: the task API passes no boxes
        a: Params = self.ctx.params
        score, box, kp = decode(self.dense(images))
        return [select((score[i], box[i], kp[i]), a.score_threshold, a.nms_iou) for i in range(images.shape[0])]

    def __call__(  # ty: ignore[invalid-method-override]
        self, image: np.ndarray, boxes: np.ndarray | None
    ) -> dict[str, np.ndarray]:
        """The faces in the image with their landmarks."""
        assert boxes is None  # noqa: S101 - the task API rejects boxes for one-stage families
        return self.estimate_batch(image, [None])[0]  # ty: ignore[invalid-argument-type]


RUNNERS = {"portable_mlx": MlxPortable}
