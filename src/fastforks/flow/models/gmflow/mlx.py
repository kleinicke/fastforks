"""GMFlow on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks.flow._mlx import MlxFlow, twin_context

from .params import SCALES, Params

if TYPE_CHECKING:
    from fastforks.flow._runner import Context


def _check(ctx: Context) -> None:
    p = ctx.params
    if p.scales not in SCALES or p.refine < 0:
        msg = f"{ctx.variant.ref}: card scales must be 1 or 2 and refine >= 0, not {p.scales!r}, {p.refine!r}"
        raise ValueError(msg)


def _skeleton(ctx: Context) -> object:
    from .net.unimatch import UniMatch  # noqa: PLC0415 - torch: a miss only

    p = ctx.params
    return UniMatch(num_scales=p.scales, upsample_factor=8 // p.scales, reg_refine=p.refine > 0, task="flow").eval()


class MlxPortable(MlxFlow):
    """The network in MLX operations (`mlx_net`), one pair per call."""

    Params = Params

    def build(self, ctx: Context) -> object:
        """The MLX network from the conversion cache (the PyTorch network and checkpoint only on a miss)."""
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        _check(ctx)

        def real() -> object:
            from fastforks._core.checkpoint import check_fits  # noqa: PLC0415 - torch: a miss only

            net = _skeleton(ctx)
            sd = twin_context(ctx).state_dict(key="model")
            check_fits(net.state_dict(), sd, f"{ctx.variant.ref} checkpoint")  # ty: ignore[unresolved-attribute]
            net.load_state_dict(sd)  # ty: ignore[unresolved-attribute]
            return net.eval()  # ty: ignore[unresolved-attribute]

        p = ctx.params
        return mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda net: mlx_net.MlxGMFlow(net, ctx.dtype, p.scales, p.refine),
            real=real,
            skeleton=lambda: _skeleton(ctx),
            sources=mlx_net.SOURCES,
        )


RUNNERS = {"portable_mlx": MlxPortable}
