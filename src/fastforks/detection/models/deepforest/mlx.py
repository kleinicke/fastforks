"""DeepForest on Apple MLX: NumPy in and out, no torch on a warm conversion cache.

An array runner (`Runner.arrays = "numpy"`): the dense network (`mlx_net`) is read from the conversion cache
(`mlx_port.recorded`; the first load of a variant converts the checkpoint, which imports torch). The rest of
`model.Portable`, the normalisation, torch's bilinear resize (no antialiasing, `recompute_scale_factor`), the padding,
the anchors, the per-level top-k, the box decoding, class-wise NMS and the rescaling, runs in NumPy with the float32
arithmetic of the torch code. `model.py` keeps the torch runners.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from fastforks.detection._nms_host import batched_nms, top_k_stable
from fastforks.detection._runner import Runner

from .params import ANCHOR_SIZES, ASPECT_RATIOS, BOX_CLIP, DIVISIBLE, Params, resize_scale

if TYPE_CHECKING:
    from fastforks.detection._runner import Context

__all__ = ["RUNNERS", "MlxPortable"]


def cell_anchors(sizes: tuple[int, ...]) -> np.ndarray:
    """`model.cell_anchors`: `[9, 4]` float32."""
    scales = np.array(sizes, np.float32)
    h_ratios = np.sqrt(np.array(ASPECT_RATIOS, np.float32))
    w_ratios = np.float32(1) / h_ratios
    ws = (w_ratios[:, None] * scales[None, :]).reshape(-1)
    hs = (h_ratios[:, None] * scales[None, :]).reshape(-1)
    return np.round(np.stack([-ws, -hs, ws, hs], 1) / np.float32(2))


def grid_anchors(cell: np.ndarray, hw: tuple[int, int], image: tuple[int, int]) -> np.ndarray:
    """`model.grid_anchors`: `[H * W * 9, 4]` float32."""
    sy = np.arange(hw[0], dtype=np.int32) * (image[0] // hw[0])
    sx = np.arange(hw[1], dtype=np.int32) * (image[1] // hw[1])
    y, x = (a.reshape(-1) for a in np.meshgrid(sy, sx, indexing="ij"))
    shifts = np.stack((x, y, x, y), 1).astype(np.float32)
    return (shifts[:, None] + cell[None]).reshape(-1, 4)


def decode(deltas: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """`model.decode` (torchvision `BoxCoder.decode_single`, weights 1) in float32."""
    widths, heights = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    ctr_x, ctr_y = boxes[:, 0] + np.float32(0.5) * widths, boxes[:, 1] + np.float32(0.5) * heights
    clip = np.float32(BOX_CLIP)
    dw, dh = np.minimum(deltas[:, 2], clip), np.minimum(deltas[:, 3], clip)
    px, py = deltas[:, 0] * widths + ctr_x, deltas[:, 1] * heights + ctr_y
    pw, ph = np.exp(dw) * widths, np.exp(dh) * heights
    half = np.float32(0.5)
    return np.stack((px - half * pw, py - half * ph, px + half * pw, py + half * ph), 1)


def _linear_taps(n_in: int, n_out: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Torch's CPU `upsample_bilinear2d` (align_corners False, the scale `in / out`): low / high index, high weight."""
    scale = np.float32(n_in / n_out)
    src = np.maximum((np.arange(n_out, dtype=np.float32) + np.float32(0.5)) * scale - np.float32(0.5), 0)
    lo = src.astype(np.int64)
    hi = np.minimum(lo + 1, n_in - 1)
    return lo, hi, (src - lo).astype(np.float32)


def bilinear(x: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """`F.interpolate(x, size, mode="bilinear", align_corners=False)` of a float32 `[1, C, H, W]` array."""
    (h, w), (nh, nw) = x.shape[-2:], size
    ylo, yhi, wy = _linear_taps(h, nh)
    xlo, xhi, wx = _linear_taps(w, nw)
    wy, wx = wy[:, None], wx[None, :]
    top, bot = x[..., ylo, :], x[..., yhi, :]
    one = np.float32(1)
    return (one - wy) * ((one - wx) * top[..., xlo] + wx * top[..., xhi]) + wy * (
        (one - wx) * bot[..., xlo] + wx * bot[..., xhi]
    )


def prepare(image: np.ndarray, p: Params, mean: np.ndarray, std: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    """`[1, 3, H, W]` RGB uint8 or in `[0, 1]` -> the normalised, resized, padded input and the resized `(h, w)`."""
    h, w = image.shape[-2:]
    x = image.astype(np.float32) / np.float32(255) if image.dtype == np.uint8 else image.astype(np.float32)
    x = (x - mean) / std
    scale = resize_scale(h, w, p)
    rh, rw = math.floor(h * scale), math.floor(w * scale)  # `recompute_scale_factor`: the output size
    if (rh, rw) != (h, w):
        x = bilinear(x, (rh, rw))
    out = np.zeros((1, 3, rh + -rh % DIVISIBLE, rw + -rw % DIVISIBLE), np.float32)
    out[..., :rh, :rw] = x
    return out, (rh, rw)


class MlxPortable(Runner):
    """Apple MLX: the dense network written in MLX operations (`mlx_net`), one image per call."""

    arrays = "numpy"
    uint8_input = True
    dtypes = ("float32", "float16")
    Params = Params
    CACHE_MB: ClassVar[dict[str, int]] = {"*": 512}  # the buffer cache this mode asks for, by variant ('*': all)

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
        super().__init__(ctx)
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415

        def real() -> Any:  # noqa: ANN401
            import torch  # noqa: PLC0415 - a cache miss only

            from .net import RetinaNet, convert  # noqa: PLC0415

            net = RetinaNet(ctx.params)
            with ctx.checkpoint_build() as apply_state:
                apply_state(net, convert(ctx.state_dict(key=None, strip="")))
            return net.eval().to(torch.float32)

        def skeleton() -> Any:  # noqa: ANN401
            from .net import RetinaNet  # noqa: PLC0415 - torch: a miss only

            return RetinaNet(ctx.params)

        self.mlx = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda net: mlx_net.network(net, ctx.dtype),
            real=real,
            skeleton=skeleton,
            sources=mlx_net.SOURCES,
        )
        self.mean = np.array(ctx.io.mean, np.float32).reshape(1, 3, 1, 1)
        self.std = np.array(ctx.io.std, np.float32).reshape(1, 3, 1, 1)
        self.cells = [cell_anchors(s) for s in ANCHOR_SIZES]
        if mb := self.CACHE_MB.get(ctx.variant.id, self.CACHE_MB.get("*", 0)):  # held while this runner lives
            from fastforks._core.mlx import request_cache  # noqa: PLC0415 - MLX only

            request_cache(self, mb)

    def __call__(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self, image: np.ndarray, score_threshold: float
    ) -> dict[str, np.ndarray]:
        """DeepForest's `predict_image` on one image."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        p: Params = self.ctx.params
        h, w = image.shape[-2:]
        x, (rh, rw) = prepare(image, p, self.mean, self.std)
        logits, deltas, sizes = self.mlx(mx.array(x))
        scores, labels, anchors, offsets = [], [], [], []
        for cell, cl, dl, hw in zip(self.cells, logits, deltas, sizes, strict=True):
            lg = np.array(cl, copy=False)
            k = lg.shape[-1]
            s = (np.float32(1) / (np.float32(1) + np.exp(-lg))).reshape(-1)
            idx = top_k_stable(s, min(p.topk_candidates, s.size))
            a = idx // k
            scores.append(s[idx])
            labels.append(idx % k)
            anchors.append(grid_anchors(cell, hw, x.shape[-2:])[a])
            offsets.append(np.array(dl, copy=False)[a])
        score = np.concatenate(scores)
        keep = np.flatnonzero(score > score_threshold)
        boxes = decode(np.concatenate(offsets)[keep], np.concatenate(anchors)[keep])
        score, label = score[keep], np.concatenate(labels)[keep]
        boxes = np.stack(
            (
                np.clip(boxes[:, 0], 0, rw),
                np.clip(boxes[:, 1], 0, rh),
                np.clip(boxes[:, 2], 0, rw),
                np.clip(boxes[:, 3], 0, rh),
            ),
            1,
        ).astype(np.float32)
        keep = batched_nms(boxes, score, label, p.nms_iou)[: p.max_detections]
        boxes, score, label = boxes[keep], score[keep], label[keep]
        ry, rx = np.float32(h) / np.float32(rh), np.float32(w) / np.float32(rw)  # torchvision `resize_boxes`
        boxes = boxes * np.array([rx, ry, rx, ry], np.float32)
        return {"boxes": boxes, "scores": score, "labels": label.astype(np.int64)}


RUNNERS = {"portable_mlx": MlxPortable}
