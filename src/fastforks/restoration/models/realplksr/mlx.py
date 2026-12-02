"""RealPLKSR on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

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
    """Apple MLX: the network written in MLX operations (`mlx_net`), Winograd convs where supported."""

    arrays = "numpy"
    dtypes = ("float32", "float16")
    Params = Params

    # the Winograd transients (75-151 MB each at 512 x 512) need the buffer cache: the export port measured 1582 ms
    # float16 at the default 128 MB, 1023 at 1024 MB; the cache is resident memory
    CACHE_MB: ClassVar[dict[str, int]] = {"*": 1024}

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
        super().__init__(ctx)
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        self.mlx = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda net: mlx_net.MlxRealPLKSR(net, ctx.dtype),
            real=lambda: _real(ctx),
            skeleton=lambda: _blank(ctx.params),
            sources=mlx_net.SOURCES,
        )
        if mb := self.CACHE_MB.get(ctx.variant.id, self.CACHE_MB.get("*", 0)):  # held while this runner lives
            from fastforks._core.mlx import request_cache  # noqa: PLC0415 - MLX only

            request_cache(self, mb)

    def __call__(self, image: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """The restored batch."""
        import numpy as np  # noqa: PLC0415

        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        out = self.mlx(mx.array(image)).astype(mx.float32)
        mx.eval(out)
        return {"image": np.array(out)}


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxPortable}
