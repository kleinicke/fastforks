"""DEFOM-Stereo on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks.stereo._mlx import MlxStereo, twin_context

from .params import Params

if TYPE_CHECKING:
    from fastforks.stereo._runner import Context


class MlxPortable(MlxStereo):
    """The network in MLX operations (`shared.mlx_defom`: no exported graph), one pair per call."""

    Params = Params
    cache_mb = 512

    def build(self, ctx: Context) -> object:
        """The MLX network from the conversion caches (the checkpoint only on a miss); no PyTorch one is kept."""
        from fastforks._core.mlx import converted  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_defom, mlx_port  # noqa: PLC0415 - imports mlx

        def real() -> object:
            from . import model  # noqa: PLC0415 - imports torch: a miss only

            return model._net(twin_context(ctx))  # noqa: SLF001

        def skeleton() -> object:
            from . import model  # noqa: PLC0415 - imports torch: a miss only

            return model._skeleton(ctx)  # noqa: SLF001

        def state() -> object:

            return twin_context(ctx).state_dict()

        dino = converted(
            ctx,
            mlx_defom.DINO_LAYOUT,
            lambda: mlx_defom.prepare_dino(state()),
            dtype=ctx.dtype,
            fp32=mlx_defom.fp32,
        )
        return mlx_port.recorded(
            ctx,
            mlx_defom.LAYOUT,
            lambda net: mlx_defom.MlxDefom(net, ctx.dtype, dino),
            real=real,
            skeleton=skeleton,
            sources=mlx_defom.SOURCES,
        )

    def __call__(self, left: np.ndarray, right: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override]
        """Disparity of a padded pair."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - MLX only

        p = self.ctx.params
        out = self.net(mx.array(left), mx.array(right), p.iters, p.scale_iters).astype(mx.float32)
        mx.eval(out)
        return {"disparity": np.array(out)}


RUNNERS = {"portable_mlx": MlxPortable}
