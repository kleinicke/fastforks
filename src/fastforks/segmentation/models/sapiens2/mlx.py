"""Sapiens2 segmentation on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks.segmentation._runner import Runner

from .params import PATCH, Params

if TYPE_CHECKING:
    import numpy as np

    from fastforks._core.mlx import mx
    from fastforks.segmentation._runner import Context

_MLX_CACHE_MB = 1024  # fixed: MLX buffer cache; the decoder's large maps are reused, not allocated zeroed per call
LEVELS = 255.0  # fixed: upstream resizes the uint8 image (levels 0..255)


class MlxPortable(Runner):
    """The network in MLX operations (`mlx_net`); the labels' resize and argmax are one kernel."""

    arrays = "numpy"
    batch = None
    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
        super().__init__(ctx)
        from fastforks._core.mlx import request_cache  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        def real() -> object:
            from .model import _load  # noqa: PLC0415 - imports torch: a miss only

            return _load(ctx)

        def skeleton() -> object:
            from .net import Sapiens2  # noqa: PLC0415 - imports torch

            return Sapiens2(ctx.params)

        self.net = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda net: mlx_net.Network(net, ctx.dtype, ctx.params.grid),
            real=real,
            skeleton=skeleton,
            sources=mlx_net.SOURCES,
        )
        request_cache(self, _MLX_CACHE_MB)

    def _low(self, image: np.ndarray) -> mx.array:
        """Logits `[B, H, W, 29]` (float32, MLX) of the resized, normalised batch."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_matting as mm  # noqa: PLC0415 - imports mlx
        from fastforks.shared.cv2_resize_np import resize  # noqa: PLC0415

        gh, gw = self.ctx.params.grid
        h, w = gh * PATCH, gw * PATCH
        kind = "area" if w < image.shape[-1] else "cubic"
        x = resize(image * LEVELS, h, w, kind) / LEVELS
        return self.net(mm.normalise(mx.array(x), self.ctx.io)).astype(mx.float32)

    def __call__(self, image: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Logits `[B, 29, H, W]` of a batch."""
        from fastforks.shared import mlx_seg  # noqa: PLC0415 - imports mlx

        return {"logits": mlx_seg.steps_scores_np(self._low(image), (tuple(image.shape[-2:]),))}

    def labels(self, image: np.ndarray) -> np.ndarray:  # ty: ignore[invalid-method-override] - an array runner
        """Labels `[B, H, W]` of a batch: the scores stay on MLX up to the argmax."""
        from fastforks.shared import mlx_seg  # noqa: PLC0415 - imports mlx

        return mlx_seg.steps_argmax_np(self._low(image), (tuple(image.shape[-2:]),))


RUNNERS = {"portable_mlx": MlxPortable}
