"""LW-DETR on Apple MLX: NumPy in and out, no torch on a warm conversion cache.

An array runner (`Runner.arrays = "numpy"`): the network (`mlx_net`) is read from the conversion cache
(`mlx_port.recorded`: the first load of a variant converts the checkpoint, which imports torch); the square resize
(Pillow's bilinear on the uint8 values), the top-k selection (the authors' `PostProcess`), the class map and the box
scaling run in NumPy. `model.py` keeps the torch runners.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks.detection._nms_host import top_k_stable
from fastforks.detection._runner import Runner

from .params import Params, class_map

if TYPE_CHECKING:
    from fastforks.detection._runner import Context

__all__ = ["RUNNERS", "MlxPortable"]

_LAYOUT = "lwdetr-v1"  # the conversion cache's layout tag of `mlx_net` (bump with its arrays)


def square(image: np.ndarray, size: int) -> np.ndarray:
    """`[B, 3, H, W]` in [0, 1] -> `[B, 3, size, size]` uint8 values as float32 (the processor's resize)."""
    from fastforks.shared.mlx_pil import pil_bilinear_planes  # noqa: PLC0415 - imports mlx

    x = np.multiply(image, np.float32(255), dtype=np.float32)  # a new array: rounded and clipped in place
    np.clip(np.round(x, out=x), 0, 255, out=x)
    if tuple(x.shape[-2:]) != (size, size):
        x = pil_bilinear_planes(x, (size, size))
    return x


class MlxPortable(Runner):
    """Apple MLX: the network written in MLX operations, one network call per batch."""

    arrays = "numpy"
    dtypes = ("float32", "float16")
    batch = None
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
        super().__init__(ctx)
        from fastforks.detection.models.lwdetr import mlx_net  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_port  # noqa: PLC0415
        from fastforks.shared.mlx_dtype import run_dtype  # noqa: PLC0415

        self.mlx = mlx_port.recorded(
            ctx,
            _LAYOUT,
            lambda net: mlx_net.MlxLWDETR(net, run_dtype(ctx), ctx.params.size),
            real=lambda: self.real(ctx),
            skeleton=lambda: self.skeleton(ctx),
            sources=(Path(mlx_net.__file__), Path(__file__)),
        )
        self.ids = class_map(self.mlx.num_labels)

    def real(self, ctx: Context) -> Any:  # noqa: ANN401 - a torch module
        """The PyTorch network with the checkpoint loaded, BatchNorms folded (float32, CPU)."""
        from fastforks.shared.seginfer import pretrained  # noqa: PLC0415 - torch

        from .model import fold_batch_norms  # noqa: PLC0415

        net: Any = pretrained(ctx, config=0, weights=1)
        fold_batch_norms(net.eval())
        return net

    def skeleton(self, ctx: Context) -> Any:  # noqa: ANN401 - a torch module
        """The same modules without weights."""
        from fastforks.shared.seginfer import transformers  # noqa: PLC0415 - torch

        from .model import fold_batch_norms  # noqa: PLC0415

        cls = getattr(transformers(), ctx.params.arch)
        net = cls(cls.config_class.from_json_file(str(ctx.weights()[0]))).eval()
        fold_batch_norms(net)
        return net

    def detect_batch(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self, images: np.ndarray, score_threshold: float
    ) -> list[dict[str, np.ndarray]]:
        """The detections of each image of `[B, 3, H, W]` (best first, at most `max_detections`), in input pixels."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        p: Params = self.ctx.params
        h, w = images.shape[-2:]
        x = square(images, p.size)  # the `/ 255` and the normalisation are folded into the patch embedding
        logits, boxes = self.mlx.raw(mx.array(np.ascontiguousarray(x, np.float32)))
        mx.eval(logits, boxes)
        logits, boxes = (np.array(a, copy=False).astype(np.float32) for a in (logits, boxes))
        scale = np.array([w, h, w, h], np.float32)
        out = []
        for lg, bx in zip(logits, boxes, strict=True):
            classes = lg.shape[-1]
            prob = (1 / (1 + np.exp(-lg.reshape(-1)))).astype(np.float32)
            order = top_k_stable(prob, p.num_select)
            query, labels, scores = order // classes, self.ids[order % classes], prob[order]
            c = bx[query]
            xyxy = np.concatenate([c[:, :2] - c[:, 2:] / 2, c[:, :2] + c[:, 2:] / 2], 1) * scale
            keep = np.flatnonzero((labels >= 0) & (scores >= score_threshold))[: p.max_detections]
            out.append({"boxes": xyxy[keep], "scores": scores[keep], "labels": labels[keep]})
        return out

    def __call__(  # ty: ignore[invalid-method-override]
        self, image: np.ndarray, score_threshold: float
    ) -> dict[str, np.ndarray]:
        """Every detection above the threshold, in input pixels."""
        return self.detect_batch(image, score_threshold)[0]


RUNNERS = {"portable_mlx": MlxPortable}
