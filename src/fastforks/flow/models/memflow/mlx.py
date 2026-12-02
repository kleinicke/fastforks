"""MemFlow on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from fastforks.flow._mlx import MlxFlow, twin_context

from .params import Params

if TYPE_CHECKING:
    from fastforks.flow._runner import Context


class MlxPortable(MlxFlow):
    """The network in MLX operations (`mlx_net`), one pair per call."""

    Params = Params
    cache_mb: ClassVar[dict[str, int]] = {"": 1024}

    def build(self, ctx: Context) -> object:
        """The MLX network from the conversion cache (the PyTorch network and checkpoint only on a miss)."""
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        def real() -> object:
            from .net import convert  # noqa: PLC0415 - torch: a miss only

            return convert(twin_context(ctx).state_dict(key="model"))

        def skeleton() -> object:
            from .net import MemFlowNet  # noqa: PLC0415 - torch: a miss only

            return MemFlowNet(ctx.params.train_avg_length).state_dict()

        return mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda sd: mlx_net.MlxMemFlow(sd, ctx.dtype, ctx.params.iters, ctx.params.train_avg_length),
            real=real,
            skeleton=skeleton,
            sources=mlx_net.SOURCES,
        )


RUNNERS = {"portable_mlx": MlxPortable}
