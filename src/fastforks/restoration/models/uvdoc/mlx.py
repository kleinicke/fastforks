"""UVDoc on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks.restoration._runner import Runner

from .params import Params

if TYPE_CHECKING:
    import numpy as np

    from fastforks.restoration._runner import Context


def _real(ctx: Context) -> object:
    from . import model  # noqa: PLC0415 - imports torch: a miss only

    return model._network(ctx)  # noqa: SLF001


def _blank(params: Params) -> object:
    from . import model  # noqa: PLC0415 - imports torch: a miss only

    return model._skeleton(params)  # noqa: SLF001


class MlxPortable(Runner):
    """Apple MLX: the network written in MLX operations (`mlx_net`); the 3-D grid head is not computed."""

    arrays = "numpy"
    dtypes = ("float32", "float16", "bfloat16")
    Params = Params

    CACHE_MB = 512  # fixed: MLX buffer cache while this runner is the active one

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
        super().__init__(ctx)
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        size = (int(ctx.params.size[0]), int(ctx.params.size[1]))
        self.mlx = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda net: mlx_net.network(net, ctx.dtype, size),
            real=lambda: _real(ctx),
            skeleton=lambda: _blank(ctx.params),
            sources=mlx_net.SOURCES,
        )
        self.net = None
        from fastforks._core.mlx import request_cache  # noqa: PLC0415 - MLX only

        request_cache(self, self.CACHE_MB)

    def __call__(self, image: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """The restored batch."""
        import numpy as np  # noqa: PLC0415

        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        out = self.mlx(mx.array(image)).astype(mx.float32)
        mx.eval(out)
        return {"image": np.array(out)}


RUNNERS = {"portable_mlx": MlxPortable}
