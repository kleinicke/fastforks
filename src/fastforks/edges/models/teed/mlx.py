"""TEED on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks.edges._runner import Runner

from .params import Params

if TYPE_CHECKING:
    import numpy as np

    from fastforks.edges._runner import Context


class MlxPortable(Runner):
    """The network written in MLX operations and Metal kernels (`mlx_net`); one image per call."""

    arrays = "numpy"
    batch = 1  # as before batching: not measured on Apple GPUs
    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the checkpoint only on a miss)."""
        super().__init__(ctx)
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        def skeleton() -> object:
            from fastforks.shared.teed import TED  # noqa: PLC0415 - imports torch: a miss only

            return TED()

        def real() -> object:
            net = skeleton()
            net.load_state_dict(ctx.state_dict())  # ty: ignore[unresolved-attribute]
            return net.eval()  # ty: ignore[unresolved-attribute]

        self.mlx = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda net: mlx_net.network(net, ctx.dtype),
            real=real,
            skeleton=skeleton,
            sources=mlx_net.SOURCES,
        )
        from fastforks._core.mlx import request_cache  # noqa: PLC0415 - imports mlx

        request_cache(self, 128)  # end to end (1080x1920) 128 MB is as fast as more in fp16, 4 % off the best in fp32

    def __call__(self, image: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Soft edge map `[B, H, W]` of `[B, 3, H, W]` RGB in `[0, 1]`."""
        import numpy as np  # noqa: PLC0415

        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.edges import _mlx  # noqa: PLC0415 - imports mlx
        from fastforks.shared.teed import mlx_net as teed  # noqa: PLC0415 - imports mlx

        x = _mlx.to_detect(mx.array(image), self.ctx.params.short_side)
        edge = teed.edge_map(self.mlx(x.transpose(0, 2, 3, 1)))
        if self.ctx.params.safe_steps:
            edge = _mlx.safe_step(edge, self.ctx.params.safe_steps)
        out = _mlx.to_input(edge, image.shape[2:]).astype(mx.float32)
        mx.eval(out)
        return {"edges": np.array(out)}


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxPortable}
