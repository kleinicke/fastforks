"""Sapiens segmentation on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks._core.errors import OptionsError
from fastforks.segmentation._runner import Runner

from .params import PATCH, Params

if TYPE_CHECKING:
    import numpy as np

    from fastforks._core.mlx import mx
    from fastforks.segmentation._runner import Context

_MLX_CACHE_MB = 1024  # fixed: MLX buffer cache; the decoder's 302 MB maps are reused, not allocated zeroed per call


class MlxPortable(Runner):
    """The network in MLX operations (`mlx_net`); the labels' resize and argmax are one kernel."""

    arrays = "numpy"
    batch = None
    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the checkpoint only on a miss)."""
        super().__init__(ctx)
        if ctx.params.stream:
            msg = "Sapiens block streaming requires CUDA"
            raise OptionsError(msg)
        from fastforks._core.mlx import request_cache  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        def real() -> object:
            from .model import _load  # noqa: PLC0415 - imports torch: a miss only

            return _load(ctx)

        def skeleton() -> object:
            from .net import Sapiens  # noqa: PLC0415 - imports torch

            return Sapiens(ctx.params)

        self.net = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda net: mlx_net.MlxSapiens(net, ctx.dtype),
            real=real,
            skeleton=skeleton,
            sources=mlx_net.SOURCES,
        )
        request_cache(self, _MLX_CACHE_MB)

    def _low(self, image: np.ndarray) -> mx.array:
        """Logits `[B, h / 2, w / 2, 28]` (float32, MLX) of the resized, normalised batch."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_matting as mm  # noqa: PLC0415 - imports mlx

        gh, gw = self.ctx.params.grid
        x = mm.normalise(mm.resize(mx.array(image), (gh * PATCH, gw * PATCH)), self.ctx.io)
        return self.net.logits(x).astype(mx.float32)

    def __call__(self, image: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Logits `[B, 28, H, W]` of a batch."""
        from fastforks.shared import mlx_seg  # noqa: PLC0415 - imports mlx

        return {"logits": mlx_seg.steps_scores_np(self._low(image), (tuple(image.shape[-2:]),))}

    def labels(self, image: np.ndarray) -> np.ndarray:  # ty: ignore[invalid-method-override] - an array runner
        """Labels `[B, H, W]` of a batch: the scores stay on MLX up to the argmax."""
        from fastforks.shared import mlx_seg  # noqa: PLC0415 - imports mlx

        return mlx_seg.steps_argmax_np(self._low(image), (tuple(image.shape[-2:]),))


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxPortable}
