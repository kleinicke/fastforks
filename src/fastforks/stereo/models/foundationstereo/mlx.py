"""FoundationStereo on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks.stereo._mlx import MlxStereo, twin_context

from .params import Params

if TYPE_CHECKING:
    from fastforks.stereo._runner import Context


class MlxPortable(MlxStereo):
    """The network in MLX operations (`mlx_foundationstereo`: no exported graph), one pair per call."""

    Params = Params
    cache_mb = 1024

    def build(self, ctx: Context) -> object:
        """The MLX network from the conversion cache (the checkpoint only on a miss); no PyTorch one is kept."""
        from fastforks._core.mlx import converted  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_foundationstereo as mlx_net  # noqa: PLC0415 - imports mlx

        prm = ctx.params

        def state() -> object:
            from . import model  # noqa: PLC0415 - imports torch: a miss only

            return twin_context(ctx).state_dict(key="model", strip="", extra=model._extra())  # noqa: SLF001

        p = converted(
            ctx,
            mlx_net.LAYOUT,
            lambda: mlx_net.prepare(state(), prm.max_disp),  # ty: ignore[invalid-argument-type]
            dtype=ctx.dtype,
            fp32=mlx_net.fp32,
        )
        return mlx_net.Engine(p, prm.encoder, prm.iters, prm.max_disp, ctx.dtype)


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxPortable}
