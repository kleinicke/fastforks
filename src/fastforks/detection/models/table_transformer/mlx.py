"""Table Transformer on Apple MLX: NumPy in and out, no torch on a warm conversion cache.

An array runner (`Runner.arrays = "numpy"`): the network (`mlx_net`) is read from the conversion cache
(`mlx_port.recorded`; the first load of a variant converts the checkpoint, which imports torch). `MaxResize` (Pillow's
bicubic on the uint8 levels, as `model.prepare`), the normalisation, the softmax and `outputs_to_objects` run on the
host. `model.py` keeps the torch runners.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from fastforks.detection._runner import Runner

from .params import Params, resized_size

if TYPE_CHECKING:
    from fastforks.detection._runner import Context

__all__ = ["RUNNERS", "MlxPortable"]


def pil_bicubic_planes(levels: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Pillow `Image.resize(BICUBIC)` of each plane of a `[1, C, H, W]` array of levels 0..255 -> float32.

    The pass order of `shared.pil_resize` (vertical first only when the height shrinks by more than twice the width's
    reduction), so the rounding between the passes matches the torch runners bit for bit.
    """
    from PIL import Image  # noqa: PLC0415 - host only

    (h, w), (nh, nw) = levels.shape[-2:], size
    planes = np.ascontiguousarray(levels, np.uint8).reshape(-1, h, w)
    out = np.empty((len(planes), nh, nw), np.float32)
    for i, plane in enumerate(planes):
        image = Image.fromarray(plane)
        if h - nh > max(0, 2 * (w - nw)) and w != nw:
            image = image.resize((w, nh), Image.Resampling.BICUBIC)
        out[i] = np.asarray(image.resize((nw, nh), Image.Resampling.BICUBIC))
    return out.reshape(*levels.shape[:-2], nh, nw)


def prepare(image: np.ndarray, p: Params, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """`[1, 3, H, W]` RGB uint8 or in `[0, 1]` -> the normalised, resized network input (float32)."""
    size = resized_size(*image.shape[-2:], p.resize_max)
    if image.dtype == np.uint8:
        x = image.astype(np.float32)
    else:
        x = np.multiply(image, np.float32(255), dtype=np.float32)
        np.round(x, out=x)
    if size != tuple(image.shape[-2:]):
        x = pil_bicubic_planes(x, size)
    return (x / np.float32(255) - mean) / std


class MlxPortable(Runner):
    """Apple MLX: the network written in MLX operations (`mlx_net`), one image per call."""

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

            from .net import TableTransformer, fold_frozen_bn  # noqa: PLC0415

            net = TableTransformer(ctx.params)
            net.load_state_dict(fold_frozen_bn(ctx.state_dict(key=None, strip="")))
            return net.eval().to(torch.float32)

        def skeleton() -> Any:  # noqa: ANN401
            from .net import TableTransformer  # noqa: PLC0415 - torch: a miss only

            return TableTransformer(ctx.params)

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
        if mb := self.CACHE_MB.get(ctx.variant.id, self.CACHE_MB.get("*", 0)):  # held while this runner lives
            from fastforks._core.mlx import request_cache  # noqa: PLC0415 - MLX only

            request_cache(self, mb)

    def __call__(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self, image: np.ndarray, score_threshold: float
    ) -> dict[str, np.ndarray]:
        """The reference's `outputs_to_objects` on one image."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        p: Params = self.ctx.params
        h, w = image.shape[-2:]
        x = prepare(image, p, self.mean, self.std)
        logits, boxes = self.mlx(mx.array(np.ascontiguousarray(x, np.float32)))
        lg, bx = (np.array(a, copy=False).astype(np.float32) for a in (logits, boxes))
        e = np.exp(lg[0] - lg[0].max(-1, keepdims=True))
        prob = e / e.sum(-1, keepdims=True)
        labels, scores = prob.argmax(-1), prob.max(-1)
        c = bx[0]
        xyxy = np.concatenate((c[:, :2] - c[:, 2:] / 2, c[:, :2] + c[:, 2:] / 2), -1) * np.array(
            [w, h, w, h], np.float32
        )
        keep = np.flatnonzero((labels != p.num_classes) & (scores >= score_threshold))  # the last is "no object"
        keep = keep[np.argsort(-scores[keep], kind="stable")][: p.max_detections]
        return {"boxes": xyxy[keep], "scores": scores[keep], "labels": labels[keep]}


RUNNERS = {"portable_mlx": MlxPortable}
