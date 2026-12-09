"""The Apple MLX runner of the RT-DETR-style families (RT-DETRv2, D-FINE): NumPy in and out, no torch on a warm cache.

An array runner (`Runner.arrays = "numpy"`): the image is NumPy `[B, 3, H, W]` (uint8 stays uint8), the resize to the
network size is Pillow's bilinear on the GPU (`shared.mlx_pil`, bit-exact as the torch runners' `pil_bilinear`), the
network is `_rtdetr_mlx`, the postprocessor (top-k over queries x classes, box decoding, threshold) runs in NumPy.
The network's MLX arrays come from the conversion cache with its stored structure (`mlx_port.recorded`,
`mlx_skeleton`): torch is imported only by the first, converting load of a variant (it reads the checkpoint into the
torch network).

A family's `mlx.py` subclasses `MlxPortable` (its `Params`, `label`, `real`, `skeleton`, `sources`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks.detection._nms_host import top_k_stable
from fastforks.detection._runner import Runner

if TYPE_CHECKING:
    from pathlib import Path

    from fastforks._core.mlx import mx
    from fastforks.detection._runner import Context

__all__ = ["MlxPortable", "prepare", "split_kept"]

_LAYOUT = "rtdetr-v4"  # the conversion cache's layout tag of `_rtdetr_mlx` (bump with its arrays)


def prepare(image: np.ndarray, size: int) -> mx.array:
    """`[B, 3, H, W]` RGB (uint8, or float in `[0, 1]`) -> the network input, float32 `[B, size, size, 3]` in `[0, 1]`.

    PIL bilinear on the uint8 image, as `_rtdetr_runner`.
    """
    from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
    from fastforks.shared.mlx_pil import pil_bilinear  # noqa: PLC0415

    x = mx.array(np.ascontiguousarray(image))
    if image.dtype != np.uint8:
        x = mx.round(x * 255).astype(mx.uint8)
    if x.shape[2:] != (size, size):
        x = pil_bilinear(x, (size, size))
    return mx.take(mx.array(np.arange(256, dtype=np.float32) / np.float32(255)), x.transpose(0, 2, 3, 1))  # exact


def split_kept(keep: np.ndarray, max_detections: int, **outputs: np.ndarray) -> list[dict[str, np.ndarray]]:
    """Per image of `keep` `[B, Q]` (bool), the rows of `outputs` `[B, Q, ...]` it keeps, at most `max_detections`.

    The rows stay in query order (`detection._runner.split_kept` on arrays).
    """
    rows = [np.flatnonzero(k)[:max_detections] for k in keep]
    return [{name: v[b][r] for name, v in outputs.items()} for b, r in enumerate(rows)]


class MlxPortable(Runner):
    """Apple MLX: the network written in MLX operations (`_rtdetr_mlx`), the rest in NumPy."""

    arrays = "numpy"
    uint8_input = True
    dtypes = ("float32", "float16")
    batch = None  # `detect_batch`: a batch of images in one network call
    label: str  # the family, in messages

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
        super().__init__(ctx)
        from fastforks.detection import _rtdetr_mlx  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_port  # noqa: PLC0415

        self.mlx = mlx_port.recorded(
            ctx,
            _LAYOUT,
            lambda net: _rtdetr_mlx.build(net, ctx.dtype),
            real=lambda: self.real(ctx),
            skeleton=lambda: self.skeleton(ctx),
            sources=(*_rtdetr_mlx.SOURCES, *self.sources()),
        )

    def real(self, ctx: Context) -> Any:  # noqa: ANN401 - a torch module
        """The PyTorch network with the checkpoint loaded (BatchNorm folded, RepVGG merged): float32, CPU."""
        raise NotImplementedError

    def skeleton(self, ctx: Context) -> Any:  # noqa: ANN401 - a torch module
        """The same network without weights (called under the meta device)."""
        raise NotImplementedError

    def sources(self) -> tuple[Path, ...]:
        """The family's files that shape the cached arrays (its network and checkpoint conversion)."""
        raise NotImplementedError

    def __call__(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self, image: np.ndarray, score_threshold: float
    ) -> dict[str, np.ndarray]:
        """Official postprocessor on one image."""
        return self.detect_batch(image, score_threshold)[0]

    def detect_batch(  # ty: ignore[invalid-method-override]
        self, images: np.ndarray, score_threshold: float
    ) -> list[dict[str, np.ndarray]]:
        """Official postprocessor on every image of `images` `[B, 3, H, W]`, one network call."""
        p: Any = self.ctx.params
        h, w = images.shape[-2:]
        logits, boxes = self.mlx.run(prepare(images, p.size))  # float32 `[B, Q, classes]`, `[B, Q, 4]`
        flat = logits.reshape(logits.shape[0], -1)
        idx = np.stack([top_k_stable(row, p.num_queries) for row in flat])  # top-k, best first (sigmoid is monotonic)
        top = np.take_along_axis(flat, idx, axis=1)
        scores = np.float32(1) / (np.float32(1) + np.exp(-top, dtype=np.float32))
        labels, query = idx % p.num_classes, idx // p.num_classes
        cx, cy, bw, bh = np.moveaxis(np.take_along_axis(boxes, query[..., None], axis=1), -1, 0)
        out = np.stack((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2), -1) * np.array(
            [w, h, w, h], dtype=np.float32
        )
        return split_kept(scores >= score_threshold, p.max_detections, boxes=out, scores=scores, labels=labels)
