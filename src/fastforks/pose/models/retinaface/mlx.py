"""RetinaFace on Apple MLX: NumPy in and out, no torch on a warm conversion cache.

An array runner (`Runner.arrays = "numpy"`): the anchors, the decoding of every anchor of the head maps and the greedy
NMS run in NumPy (as `model.decode` / `select`), the network (with the BGR input transform) is `mlx_net` read from the
conversion cache (`mlx_port.recorded`: the first load of a variant converts the checkpoint, which imports torch).
`model.py` keeps the torch runners.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from fastforks.pose._host import nms
from fastforks.pose._runner import Runner

from .params import ANCHORS, HEAD, LANDMARKS, MIN_SIZES, STEPS, VARIANCE, Params

if TYPE_CHECKING:
    from fastforks.pose._runner import Context

__all__ = ["RUNNERS", "MlxPortable"]


def anchors(h: int, w: int) -> np.ndarray:
    """`[N, 4]` (cx, cy, side, side) in input pixels, upstream `PriorBox` order: level, row, column, anchor."""
    out = []
    for step, sizes in zip(STEPS, MIN_SIZES, strict=True):
        ys = (np.arange(math.ceil(h / step), dtype=np.float32) + 0.5) * step
        xs = (np.arange(math.ceil(w / step), dtype=np.float32) + 0.5) * step
        cy, cx, side = np.meshgrid(ys, xs, np.array(sizes, np.float32), indexing="ij")
        out.append(np.stack([cx, cy, side, side], -1).reshape(-1, 4))
    return np.concatenate(out)


def decode(maps: tuple[np.ndarray, ...], h: int, w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every anchor of float32 head maps `[B, HEAD, h, w]` of `h` x `w` images: scores, boxes, landmarks."""
    rows = np.concatenate([m.transpose(0, 2, 3, 1).reshape(m.shape[0], -1, HEAD) for m in maps], 1)
    bn, n = rows.shape[0], rows.shape[1] * ANCHORS
    c, b = 2 * ANCHORS, 6 * ANCHORS
    logits, box, lms = rows[..., :c].reshape(bn, n, 2), rows[..., c:b].reshape(bn, n, 4), rows[..., b:]
    score = 1 / (1 + np.exp(logits[..., 0] - logits[..., 1]))  # = softmax(logits)[..., 1]
    prior = anchors(h, w)
    centre, side = prior[:, :2], prior[:, 2:]
    xy = centre + box[..., :2] * VARIANCE[0] * side
    wh = side * np.exp(box[..., 2:] * VARIANCE[1])
    boxes = np.concatenate([xy - wh / 2, xy + wh / 2], -1)
    kp = centre[:, None] + lms.reshape(bn, n, LANDMARKS, 2) * VARIANCE[0] * side[:, None]
    return score, boxes, kp


def select(cells: tuple[np.ndarray, np.ndarray, np.ndarray], threshold: float, iou: float) -> dict[str, np.ndarray]:
    """The faces of one image from its decoded anchors: threshold, best first, suppression."""
    score, boxes, kp = cells
    idx = np.nonzero(score > threshold)[0]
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
        from .net import RetinaFace, convert  # noqa: PLC0415 - torch

        net = RetinaFace(ctx.params)
        net.load_state_dict(convert(ctx.state_dict()))
        return net.eval()

    def skeleton(self, ctx: Context) -> object:
        """The same network without weights."""
        from .net import RetinaFace  # noqa: PLC0415 - torch

        return RetinaFace(ctx.params)

    def dense(self, image: np.ndarray) -> tuple[np.ndarray, ...]:
        """float32 head maps of `image` `[B, 3, H, W]` RGB in [0, 1]."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        x = mx.array(np.ascontiguousarray(image, np.float32))
        return tuple(np.array(m, copy=False) for m in self.mlx(x))

    def estimate_batch(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self, images: np.ndarray, boxes: list[np.ndarray]
    ) -> list[dict[str, np.ndarray]]:
        """The faces of each image of `[B, 3, H, W]`."""
        assert all(b is None for b in boxes)  # noqa: S101 - one-stage: the task API passes no boxes
        a: Params = self.ctx.params
        score, box, kp = decode(self.dense(images), *images.shape[-2:])
        return [select((score[i], box[i], kp[i]), a.score_threshold, a.nms_iou) for i in range(images.shape[0])]

    def __call__(  # ty: ignore[invalid-method-override]
        self, image: np.ndarray, boxes: np.ndarray | None
    ) -> dict[str, np.ndarray]:
        """The faces in the image with their landmarks."""
        assert boxes is None  # noqa: S101 - the task API rejects boxes for one-stage families
        return self.estimate_batch(image, [None])[0]  # ty: ignore[invalid-argument-type]


RUNNERS = {"portable_mlx": MlxPortable}
