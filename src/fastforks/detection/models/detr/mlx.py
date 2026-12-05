"""DETR on Apple MLX: NumPy in and out, no torch on a warm conversion cache.

An array runner (`Runner.arrays = "numpy"`): the network (`mlx_net`) is read from the conversion cache
(`mlx_port.recorded`; the first load of a variant converts the checkpoint, which imports torch). The resize (Pillow's
bilinear on the uint8 values), the normalisation, the softmax, the class map and the box scaling run in NumPy, as
`model.Portable` does in torch. `model.py` keeps the torch runners.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from fastforks.detection._runner import Runner

from .params import MEAN, STD, Params, class_ids, resized_size

if TYPE_CHECKING:
    from fastforks.detection._runner import Context

__all__ = ["RUNNERS", "MlxPortable"]


def prepare(image: np.ndarray, p: Params) -> np.ndarray:
    """`[1, 3, H, W]` RGB in `[0, 1]` -> the normalised, resized network input (float32)."""
    from fastforks.shared.mlx_pil import pil_bilinear_planes  # noqa: PLC0415 - imports mlx

    size = resized_size(*image.shape[-2:], p.min_size, p.max_size)
    x = np.multiply(image, np.float32(255), dtype=np.float32)  # a new array: rounded in place
    np.round(x, out=x)
    if size != tuple(image.shape[-2:]):
        x = pil_bilinear_planes(x, size)
    mean, std = (np.array(v, np.float32).reshape(1, 3, 1, 1) for v in (MEAN, STD))
    return (x / np.float32(255) - mean) / std


class MlxPortable(Runner):
    """Apple MLX: the network written in MLX operations (`mlx_net`), one image per call."""

    arrays = "numpy"
    dtypes = ("float32", "float16")
    Params = Params
    CACHE_MB: ClassVar[dict[str, int]] = {"*": 1024}  # the buffer cache this mode asks for, by variant ('*': all)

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
            from .net import Detr  # noqa: PLC0415 - torch: a miss only

            return Detr(ctx.params)

        self.mlx = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda net: mlx_net.network(net, ctx.dtype),
            real=real,
            skeleton=skeleton,
            sources=mlx_net.SOURCES,
        )
        self.ids = class_ids(ctx.params.num_classes)
        if mb := self.CACHE_MB.get(ctx.variant.id, self.CACHE_MB.get("*", 0)):  # held while this runner lives
            from fastforks._core.mlx import request_cache  # noqa: PLC0415 - MLX only

            request_cache(self, mb)

    def __call__(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self, image: np.ndarray, score_threshold: float
    ) -> dict[str, np.ndarray]:
        """Official `PostProcess` on one image, with the `coco-80` label mapping."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        p: Params = self.ctx.params
        h, w = image.shape[-2:]
        logits, boxes = self.mlx(mx.array(np.ascontiguousarray(prepare(image, p), np.float32)))
        mx.eval(logits, boxes)
        lg, bx = (np.array(a, copy=False).astype(np.float32) for a in (logits, boxes))
        e = np.exp(lg[0] - lg[0].max(-1, keepdims=True))
        prob = (e / e.sum(-1, keepdims=True))[:, :-1]
        ids, scores = prob.argmax(-1), prob.max(-1)
        c = bx[0]
        xyxy = np.concatenate((c[:, :2] - c[:, 2:] / 2, c[:, :2] + c[:, 2:] / 2), -1) * np.array(
            [w, h, w, h], np.float32
        )
        labels = self.ids[ids]
        keep = np.flatnonzero((labels >= 0) & (scores >= score_threshold))
        keep = keep[np.argsort(-scores[keep], kind="stable")][: p.max_detections]
        return {"boxes": xyxy[keep], "scores": scores[keep], "labels": labels[keep]}


RUNNERS = {"portable_mlx": MlxPortable}
