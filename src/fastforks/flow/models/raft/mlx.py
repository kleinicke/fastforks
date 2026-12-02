"""RAFT on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks.flow._mlx import MlxFlow, twin_context

from .params import Params

if TYPE_CHECKING:
    from fastforks.flow._runner import Context


class MlxPortable(MlxFlow):
    """The network in MLX operations (`mlx_net`), one pair per call."""

    Params = Params
    cache_mb = 1024

    def build(self, ctx: Context) -> object:
        """The MLX network from the conversion cache (the checkpoint only on a miss)."""
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        def real() -> object:
            from fastforks._core.checkpoint import check_fits  # noqa: PLC0415 - torch: a miss only

            from .net import RAFT  # noqa: PLC0415

            net = RAFT(_cfg(ctx))  # ty: ignore[invalid-argument-type]
            sd = twin_context(ctx).state_dict()
            check_fits(net.state_dict(), sd, f"{ctx.variant.ref} checkpoint")
            net.load_state_dict(sd)
            return net.eval()

        def skeleton() -> object:
            from .net import RAFT  # noqa: PLC0415 - torch: a miss only

            return RAFT(_cfg(ctx)).eval()  # ty: ignore[invalid-argument-type]

        return mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda net: mlx_net.MlxRAFT(net, ctx.dtype, ctx.params.iters),
            real=real,
            skeleton=skeleton,
            sources=mlx_net.SOURCES,
        )


def _cfg(ctx: Context) -> object:
    from .net import LARGE, SMALL  # noqa: PLC0415 - torch: a miss only

    return LARGE if ctx.params.size == "large" else SMALL


RUNNERS = {"portable_mlx": MlxPortable}
