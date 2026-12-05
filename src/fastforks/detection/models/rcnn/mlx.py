"""detectron2 Mask / Faster R-CNN on Apple MLX: NumPy in and out, no torch on a warm conversion cache.

An array runner (`Runner.arrays = "numpy"`): the network, ROIAlign and the heads are `mlx_net`'s (weights from the
conversion cache; the first load of a variant converts the checkpoint, which imports torch). The rest of
`model._Select`, the input preparation (Pillow's bilinear resize), anchors, proposal selection, box decoding, class-wise
NMS and the mask pasting, runs in NumPy with the same arithmetic as the torch code on the CPU. `model.py` keeps the
torch runners.
"""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks.detection._nms_host import batched_nms
from fastforks.detection._runner import Runner

from .params import (
    BOX_WEIGHTS,
    CANONICAL_LEVEL,
    CANONICAL_SIZE,
    MASK_THRESHOLD,
    PIXEL_MEAN_BGR,
    RPN_WEIGHTS,
    SCALE_CLAMP,
    Params,
    resized_size,
)

if TYPE_CHECKING:
    from fastforks.detection._runner import Context

__all__ = ["RUNNERS", "MlxPortable"]


def prepare(image: np.ndarray, p: Params) -> tuple[np.ndarray, tuple[int, int]]:
    """`[1, 3, H, W]` RGB in `[0, 1]` -> the padded BGR network input (float32) and the resized `(h, w)`."""
    from fastforks.shared.mlx_pil import pil_bilinear_planes  # noqa: PLC0415 - imports mlx

    size = resized_size(*image.shape[-2:], p.min_size, p.max_size)
    x = np.multiply(image, np.float32(255), dtype=np.float32)  # a new array: rounded in place
    np.round(x, out=x)
    if size != tuple(image.shape[-2:]):
        x = pil_bilinear_planes(x, size)
    x = x[:, ::-1] - np.array(PIXEL_MEAN_BGR, np.float32).reshape(1, 3, 1, 1)
    d = p.size_divisibility
    return np.pad(x, ((0, 0), (0, 0), (0, -x.shape[-2] % d), (0, -x.shape[-1] % d))).astype(np.float32), size


def cell_anchors(size: int, ratios: list[float]) -> np.ndarray:
    """detectron2 `generate_cell_anchors` for one size: `[len(ratios), 4]`."""
    out = []
    for ar in ratios:
        w = math.sqrt(size**2.0 / ar)
        h = ar * w
        out.append([-w / 2.0, -h / 2.0, w / 2.0, h / 2.0])
    return np.array(out, np.float32)


def grid_anchors(cell: np.ndarray, hw: tuple[int, int], stride: int) -> np.ndarray:
    """detectron2 `_grid_anchors` (offset 0) of one level: `[h * w * A, 4]`."""
    y, x = np.meshgrid(
        np.arange(0, hw[0] * stride, stride, dtype=np.float32),
        np.arange(0, hw[1] * stride, stride, dtype=np.float32),
        indexing="ij",
    )
    x, y = x.reshape(-1), y.reshape(-1)
    shifts = np.stack((x, y, x, y), 1)
    return (shifts.reshape(-1, 1, 4) + cell.reshape(1, -1, 4)).reshape(-1, 4)


def box_levels(boxes: np.ndarray, levels: int) -> np.ndarray:
    """detectron2 `assign_boxes_to_levels`: the pyramid level (0: P2) each of `[R, 4]` boxes is pooled from."""
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    lvl = np.floor(CANONICAL_LEVEL + np.log2(np.sqrt(area) / CANONICAL_SIZE + np.float32(1e-8)))
    return (np.clip(lvl, 2, 1 + levels) - 2).astype(np.int64)


def apply_deltas(deltas: np.ndarray, boxes: np.ndarray, weights: tuple[float, ...]) -> np.ndarray:
    """detectron2 `Box2BoxTransform.apply_deltas`: `[R, K * 4]` deltas on `[R, 4]` boxes -> `[R, K * 4]` boxes."""
    deltas = deltas.astype(np.float32)
    widths, heights = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    ctr_x, ctr_y = boxes[:, 0] + np.float32(0.5) * widths, boxes[:, 1] + np.float32(0.5) * heights
    wx, wy, ww, wh = (np.float32(v) for v in weights)
    dx, dy = deltas[:, 0::4] / wx, deltas[:, 1::4] / wy
    dw = np.minimum(deltas[:, 2::4] / ww, np.float32(SCALE_CLAMP))
    dh = np.minimum(deltas[:, 3::4] / wh, np.float32(SCALE_CLAMP))
    px, py = dx * widths[:, None] + ctr_x[:, None], dy * heights[:, None] + ctr_y[:, None]
    pw, ph = np.exp(dw) * widths[:, None], np.exp(dh) * heights[:, None]
    out = np.stack(
        (px - np.float32(0.5) * pw, py - np.float32(0.5) * ph, px + np.float32(0.5) * pw, py + np.float32(0.5) * ph), -1
    )
    return out.reshape(deltas.shape).astype(np.float32)


def clip(boxes: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """detectron2 `Boxes.clip` of `[R, 4]` boxes to `(h, w)`."""
    h, w = size
    return np.stack(
        (
            np.clip(boxes[:, 0], 0, w),
            np.clip(boxes[:, 1], 0, h),
            np.clip(boxes[:, 2], 0, w),
            np.clip(boxes[:, 3], 0, h),
        ),
        -1,
    ).astype(np.float32)


def nonempty(boxes: np.ndarray) -> np.ndarray:
    """detectron2 `Boxes.nonempty` (threshold 0)."""
    return (boxes[:, 2] - boxes[:, 0] > 0) & (boxes[:, 3] - boxes[:, 1] > 0)


def _taps(coord: np.ndarray, m: int) -> np.ndarray:
    """Bilinear weights `[n, m]` of `m` source samples at the (align_corners=False) pixel coordinates `coord`."""
    pos = ((coord + np.float32(1)) * np.float32(m) - np.float32(1)) / np.float32(2)
    lo = np.floor(pos)
    f = (pos - lo).astype(np.float32)
    w = np.zeros((len(coord), m), np.float32)
    rows = np.arange(len(coord))
    for off, wt in ((0, np.float32(1) - f), (1, f)):
        i = lo.astype(np.int64) + off
        ok = (i >= 0) & (i < m)
        np.add.at(w, (rows[ok], i[ok]), wt[ok])
    return w


def paste_masks(masks: np.ndarray, boxes: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """detectron2 `paste_masks_in_image` (threshold 0.5, CPU: per box): `[N, 1, M, M]` -> `[N, h, w]` bool."""
    n, (h, w) = masks.shape[0], size
    out = np.zeros((n, h, w), bool)
    for i in range(n):
        x0, y0, x1, y1 = boxes[i]
        x0i, y0i = int(max(math.floor(x0) - 1, 0)), int(max(math.floor(y0) - 1, 0))
        x1i, y1i = int(min(math.ceil(x1) + 1, w)), int(min(math.ceil(y1) + 1, h))
        iy = (np.arange(y0i, y1i, dtype=np.float32) + np.float32(0.5) - y0) / (y1 - y0) * np.float32(2) - np.float32(1)
        ix = (np.arange(x0i, x1i, dtype=np.float32) + np.float32(0.5) - x0) / (x1 - x0) * np.float32(2) - np.float32(1)
        m = masks[i, 0].astype(np.float32)
        patch = _taps(iy, m.shape[0]) @ m @ _taps(ix, m.shape[1]).T
        out[i, y0i:y1i, x0i:x1i] = patch >= MASK_THRESHOLD
    return out


class MlxPortable(Runner):
    """Apple MLX: the network, ROIAlign and the heads on MLX (`mlx_net`), the selection in NumPy.

    Float16 runs the convolutions, the pooled features and the box head's FCs in half precision; the RPN maps, the
    box predictor and the mask logits are float32, as are all boxes.
    """

    arrays = "numpy"
    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights and build the MLX network."""
        super().__init__(ctx)
        from fastforks._core.mlx import converted, request_cache  # noqa: PLC0415 - needs the mlx extra

        from . import mlx_net  # noqa: PLC0415

        p: Params = ctx.params
        self.cells = [cell_anchors(s, p.aspect_ratios) for s in p.anchor_sizes]

        def build() -> dict[str, Any]:
            import torch  # noqa: PLC0415 - a cache miss only

            from fastforks._core.checkpoint import NUMPY_ARRAYS  # noqa: PLC0415

            from .net import fold_frozen_bn  # noqa: PLC0415

            twin = dataclasses.replace(ctx, dtype="float32", device=torch.device("cpu"))
            return mlx_net.prepare(fold_frozen_bn(twin.state_dict(key="model", strip="", extra=NUMPY_ARRAYS)), p)

        self.net = mlx_net.Net(converted(ctx, mlx_net.LAYOUT, build, dtype=ctx.dtype, fp32=mlx_net.FP32), p, ctx.dtype)
        # The stepped dense pass returns each step's transients to the buffer cache: at the 128 MB base limit they go
        # back to the system and are allocated again (800 x 1344 float16 136 ms, float32 193). 512 MB keeps float16 at
        # 124 ms in a 1148 MB footprint; float32 needs 1024 MB (145 ms, 1823 MB; 175 ms at 512).
        request_cache(self, 512 if ctx.dtype == "float16" else 1024)

    def _top_proposals(
        self, maps: list[tuple[np.ndarray, np.ndarray, tuple[int, int]]], size: tuple[int, int]
    ) -> np.ndarray:
        """detectron2 `find_top_rpn_proposals` (inference, one image): `[R, 4]` boxes."""
        p: Params = self.ctx.params
        boxes, scores, lvls = [], [], []
        for i, (obj, dl, hw) in enumerate(maps):
            idx = np.argsort(-obj, kind="stable")[: min(p.pre_nms_topk, obj.size)]
            anchors = grid_anchors(self.cells[i], hw, 2 ** (i + 2))
            boxes.append(apply_deltas(dl[idx], anchors[idx], RPN_WEIGHTS))
            scores.append(obj[idx])
            lvls.append(np.full(len(idx), i, np.int64))
        b, s, lv = np.concatenate(boxes), np.concatenate(scores), np.concatenate(lvls)
        valid = np.isfinite(b).all(1) & np.isfinite(s)
        b, s, lv = b[valid], s[valid], lv[valid]
        b = clip(b, size)
        keep = nonempty(b)
        b, s, lv = b[keep], s[keep], lv[keep]
        return b[batched_nms(b, s, lv, p.rpn_nms)[: p.post_nms_topk]]

    def _select(
        self, logits: np.ndarray, deltas: np.ndarray, proposals: np.ndarray, size: tuple[int, int], threshold: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """detectron2 `fast_rcnn_inference_single_image` on the box predictor's outputs: boxes, scores, classes."""
        p: Params = self.ctx.params
        boxes = apply_deltas(deltas, proposals, BOX_WEIGHTS)
        e = np.exp(logits - logits.max(-1, keepdims=True))
        scores = (e / e.sum(-1, keepdims=True)).astype(np.float32)
        valid = np.isfinite(boxes).all(1) & np.isfinite(scores).all(1)
        boxes, scores = boxes[valid], scores[valid]
        scores = scores[:, :-1]
        boxes = clip(boxes.reshape(-1, 4), size).reshape(-1, boxes.shape[1] // 4, 4)
        r, k = np.nonzero(scores > threshold)
        boxes, scores = boxes[r, k], scores[r, k]
        keep = batched_nms(boxes, scores, k, p.box_nms)[: p.max_detections]
        return boxes[keep], scores[keep], k[keep]

    def __call__(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self, image: np.ndarray, score_threshold: float
    ) -> dict[str, np.ndarray]:
        """detectron2 `DefaultPredictor` on one image."""
        p: Params = self.ctx.params
        h, w = image.shape[-2:]
        x, size = prepare(image, p)
        levels, maps = self.net.dense(x)
        proposals = self._top_proposals(maps, size)
        logits, deltas = self.net.box_head(levels, proposals, box_levels(proposals, len(levels)))
        boxes, scores, classes = self._select(logits, deltas, proposals, size, score_threshold)
        probs = self.net.mask_head(levels, boxes, box_levels(boxes, len(levels)), classes) if p.mask else None
        boxes = boxes.copy()
        boxes[:, 0::2] *= np.float32(w / size[1])
        boxes[:, 1::2] *= np.float32(h / size[0])
        boxes = clip(boxes, (h, w))
        keep = np.flatnonzero(nonempty(boxes))
        out = {"boxes": boxes[keep], "scores": scores[keep], "labels": classes[keep].astype(np.int64)}
        if probs is not None:
            out["masks"] = paste_masks(probs[keep], out["boxes"], (h, w))
        return out


RUNNERS = {"portable_mlx": MlxPortable}
