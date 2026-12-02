"""LVFace on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks.retrieval._runner import Runner

from .params import Params

if TYPE_CHECKING:
    import numpy as np

    from fastforks.retrieval._runner import Context


class MlxPortable(Runner):
    """The network written in MLX operations (`mlx_net`), from the conversion cache."""

    arrays = "numpy"
    Params = Params
    dtypes = ("float32", "float16")
    batch = None

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
        super().__init__(ctx)
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        p = ctx.params
        norm = (tuple(ctx.io.mean), tuple(ctx.io.std))

        def real() -> object:
            from .model import _network  # noqa: PLC0415 - imports torch: a first conversion only

            return _network(ctx)

        def skeleton() -> object:
            from .model import _skeleton  # noqa: PLC0415 - imports torch: only without a stored structure

            return _skeleton(p)

        self.mlx = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda net: mlx_net.Engine(net, ctx.dtype, p.size, p.heads, norm),
            real=real,
            skeleton=skeleton,
            sources=mlx_net.SOURCES,
        )

    def __call__(self, image: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Descriptors `[B, dim]` float32 of `[B, 3, H, W]` RGB in `[0, 1]`."""
        import numpy as np  # noqa: PLC0415

        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        return {"descriptor": np.array(self.mlx(mx.array(image)))}


RUNNERS = {"portable_mlx": MlxPortable}
