"""OneFormer (semantic task) on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache.

The network is `shared.mlx_maskformer`'s (arrays from the conversion cache); the test-time protocol of
`model.py` (resize, normalise, pad, the semantic inference) runs on MLX. The scores of a row chunk are one kernel
(both mask resizes and the sigmoid, `mlx_seg.mask_sigmoid_rows`) and one matrix product with the class
probabilities, so the masks never leave MLX and are never image-size.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks.segmentation._runner import Runner
from fastforks.shared.seg_size import target_size

from .params import Params

if TYPE_CHECKING:
    from collections.abc import Iterator

    from fastforks._core.mlx import mx
    from fastforks.segmentation._runner import Context

_ROW_CHUNK = 1 << 26  # fixed: mask-logit elements per row chunk of the semantic scores


class MlxPortable(Runner):
    """The network written in MLX operations, the semantic inference too."""

    arrays = "numpy"
    probabilities = True  # class softmax x mask sigmoid, summed over the queries
    batch = None
    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache."""
        super().__init__(ctx)
        from fastforks._core.mlx import request_cache  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_maskformer as mlx_net  # noqa: PLC0415 - imports mlx

        self.mlx = mlx_net.load(ctx, "OneFormer", ctx.params.task_tokens)
        request_cache(self, mlx_net.cache_mb(ctx.dtype))

    def _rows(self, image: np.ndarray) -> Iterator[tuple[int, mx.array]]:
        """`(row, [rows * W, 150])` scores of one image `[1, 3, H, W]` in the run dtype, row chunk by row chunk."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_matting as mm  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_seg  # noqa: PLC0415 - imports mlx

        h, w = image.shape[-2:]
        rh, rw = target_size(h, w, self.ctx.params.resize)
        x = mx.array(image, dtype=mx.float32)
        if (rh, rw) != (h, w):  # PIL's antialiased downscale: the shrinking axis widens its filter
            x = mm.resize_aa(x, (rh, rw)) if rh < h or rw < w else mm.resize(x, (rh, rw))
        pad = self.ctx.params.pad
        x = mm.normalise(x, self.ctx.io)
        x = mx.pad(x, [(0, 0), (0, 0), (0, -rh % pad), (0, -rw % pad)])  # zeros after normalisation
        low, classes = self.mlx.raw(x)
        dtype = getattr(mx, self.ctx.dtype)
        probs = mx.softmax(classes, axis=-1)[:, :-1].astype(dtype)
        low = low.astype(mx.float32)  # `mask_sigmoid_rows` reads float32 logits
        mx.eval(low, probs)
        del classes
        step = max(1, _ROW_CHUNK // (low.shape[-1] * w))
        sizes = (x.shape[-2:], (rh, rw), (h, w))
        for r0 in range(0, h, step):
            yield r0, mlx_seg.mask_sigmoid_rows(low, sizes, (r0, min(r0 + step, h)), dtype) @ probs

    def _one(self, image: np.ndarray) -> np.ndarray:
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        h, w = image.shape[-2:]
        out = None
        for r0, s in self._rows(image):
            rows = np.array(s.astype(mx.float32)).reshape(-1, w, s.shape[-1])
            if out is None:
                out = np.empty((1, s.shape[-1], h, w), np.float32)
            out[0, :, r0 : r0 + rows.shape[0]] = rows.transpose(2, 0, 1)
        assert out is not None  # noqa: S101 - at least one row
        return out

    def __call__(self, image: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Semantic logits `[B, 150, H, W]` float32 of a batch (one forward pass per image)."""
        return {"logits": np.concatenate([self._one(im[None]) for im in image])}

    def labels(self, image: np.ndarray) -> np.ndarray:  # ty: ignore[invalid-method-override] - an array runner
        """Labels `[B, H, W]` of a batch: the argmax of each row chunk's scores on MLX."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        h, w = image.shape[-2:]
        out = []
        for im in image:
            parts = []
            for _, s in self._rows(im[None]):
                parts.append(mx.argmax(s, axis=-1))
                mx.eval(parts[-1])  # the chunk's masks and scores are freed before the next chunk's are made
            out.append(mx.concatenate(parts).reshape(h, w))
        labels = mx.stack(out)
        mx.eval(labels)
        return np.array(labels).astype(np.int64)


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxPortable}
