"""ReCoVEr on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from fastforks.flow._mlx import MlxFlow, twin_context

from .params import Params

if TYPE_CHECKING:
    from fastforks.flow._runner import Context


class MlxPortable(MlxFlow):
    """The network in MLX operations (`mlx_net`), one pair per call."""

    Params = Params
    cache_mb: ClassVar[dict[str, int]] = {"recover-cx": 256, "recover-rn:float16": 256}

    def build(self, ctx: Context) -> object:
        """The MLX network from the conversion cache (the PyTorch network and checkpoint only on a miss)."""
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        def real() -> object:

            return twin_context(ctx).state_dict()

        def skeleton() -> object:
            from .net import ReCoVEr  # noqa: PLC0415 - torch: a miss only

            return ReCoVEr(ctx.params.arch).state_dict()

        return mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda sd: mlx_net.MlxReCoVEr(sd, ctx.params.arch, ctx.dtype, ctx.params.iters),
            real=real,
            skeleton=skeleton,
            sources=mlx_net.SOURCES,
        )


RUNNERS = {"portable_mlx": MlxPortable}
