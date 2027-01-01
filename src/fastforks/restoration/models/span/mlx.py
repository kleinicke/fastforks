"""SPAN on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from fastforks.restoration._runner import Runner

from .params import Params, caps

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
    """Apple MLX: the network written in MLX operations (`mlx_net`)."""

    arrays = "numpy"
    dtypes = ("float32", "float16")
    Params = Params

    KERNELS = False
    CACHE_MB: ClassVar[dict[str, int]] = {}  # the buffer cache this mode asks for, by variant ('*': all)

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts and fuses the checkpoint's weights)."""
        super().__init__(ctx)
        import numpy as np  # noqa: PLC0415

        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        kernels = self.KERNELS and ctx.dtype == "float16"  # float32 runs as portable (as the graph port's kernels)
        self.mlx = mlx_port.recorded(
            ctx,
            f"{mlx_net.LAYOUT}-{'kernels' if kernels else 'portable'}",
            lambda net: mlx_net.network(net, ctx.dtype, kernels=kernels),
            real=lambda: _real(ctx),
            skeleton=lambda: _blank(ctx.params),
            sources=mlx_net.SOURCES,
        )
        limits = caps(ctx.params, np.array(self.mlx.first["b"]))
        if limits is not None:
            self.mlx.cap(limits)
        self.net = None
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


class MlxKernels(MlxPortable):
    """Apple MLX, float16: the wide 3 x 3 convs through `conv_mlx`'s Winograd kernel."""

    KERNELS = True
    # 512 x 512 float16: 72 / 65 / 61 ms at a 128 / 512 / 1024 MB buffer cache (the graph port's 512)
    CACHE_MB: ClassVar[dict[str, int]] = {"*": 512}


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxKernels}
