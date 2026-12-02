"""CREStereo on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks.stereo._mlx import MlxStereo

from .params import Params

if TYPE_CHECKING:
    from types import ModuleType

    from fastforks.stereo._runner import Context


class MlxPortable(MlxStereo):
    """The network in MLX array operations (`mlx_net`, `mlx_ops`), one pair per call."""

    Params = Params

    def _ops(self) -> ModuleType:
        from . import mlx_ops  # noqa: PLC0415 - imports mlx

        return mlx_ops

    def build(self, ctx: Context) -> object:
        """The MLX network from the conversion cache (the checkpoint only on a miss); no PyTorch one is kept."""
        from . import mlx_net  # noqa: PLC0415 - imports mlx

        engine = mlx_net.Engine(ctx, self._ops())
        iters = ctx.params.iters
        return lambda left, right: engine(left, right, iters)


class MlxKernels(MlxPortable):
    """Correlation, GRU (Winograd 1x5 / 5x1), instance norm and upsampling as Metal kernels run by MLX."""

    def _ops(self) -> ModuleType:
        from fastforks.kernels.crestereo_mlx import ops  # noqa: PLC0415 - imports mlx

        return ops


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxKernels}
