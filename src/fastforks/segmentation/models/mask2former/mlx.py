"""Mask2Former on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache.

The network is `shared.mlx_maskformer`'s (arrays from the conversion cache); the test-time protocol of
`model.py` (resize, normalise, pad, the semantic inference) runs on MLX.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks.segmentation._runner import Runner
from fastforks.shared.seg_size import target_size

from .params import Params

if TYPE_CHECKING:
    from fastforks._core.mlx import mx
    from fastforks.segmentation._runner import Context

_ROW_CHUNK = 1 << 26  # fixed: mask-logit elements per row chunk of the MLX scores (100 queries: 640 x 2560 in 1)


class MlxPortable(Runner):
    """The network written in MLX operations, the semantic inference too.

    The scores at the resized image size are one kernel (the mask resize to the padded size, the crop and the
    sigmoid, `mlx_seg.mask_sigmoid_rows`) and one matrix product with the class probabilities per row chunk; the
    labels' resize and argmax are one kernel.
    """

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

        self.mlx = mlx_net.load(ctx, "Mask2Former")
        request_cache(self, mlx_net.cache_mb(ctx.dtype))

    def _scores(self, image: np.ndarray) -> mx.array:
        """`[1, rh, rw, 150]` float32 scores of one image `[1, 3, H, W]` (computed in the run dtype)."""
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
        step = max(1, _ROW_CHUNK // (low.shape[-1] * rw))
        sizes = (x.shape[-2:], (rh, rw), (rh, rw))
        parts = []
        for r0 in range(0, rh, step):
            parts.append(mlx_seg.mask_sigmoid_rows(low, sizes, (r0, min(r0 + step, rh)), dtype) @ probs)
            mx.eval(parts[-1])
        return mx.concatenate(parts).reshape(1, rh, rw, -1).astype(mx.float32)

    def __call__(self, image: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Semantic logits `[B, 150, H, W]` float32 of a batch (one forward pass per image)."""
        from fastforks.shared import mlx_seg  # noqa: PLC0415 - imports mlx

        size = (tuple(image.shape[-2:]),)
        return {"logits": np.concatenate([mlx_seg.steps_scores_np(self._scores(im[None]), size) for im in image])}

    def labels(self, image: np.ndarray) -> np.ndarray:  # ty: ignore[invalid-method-override] - an array runner
        """Labels `[B, H, W]` of a batch: the scores stay on MLX up to the argmax (one kernel with the resize)."""
        from fastforks.shared import mlx_seg  # noqa: PLC0415 - imports mlx

        size = tuple(image.shape[-2:])
        return np.concatenate([mlx_seg.resize_argmax_np(self._scores(im[None]), size) for im in image])


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxPortable}
