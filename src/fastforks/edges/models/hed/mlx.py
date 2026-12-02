"""HED on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks.edges._runner import Runner

from .params import Params

if TYPE_CHECKING:
    import numpy as np

    from fastforks.edges._runner import Context


class MlxPortable(Runner):
    """The network written in MLX operations (`mlx_net`); the side maps' resize and average on MLX too."""

    arrays = "numpy"
    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the checkpoint only on a miss)."""
        super().__init__(ctx)
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        def skeleton() -> object:
            from . import model  # noqa: PLC0415 - imports torch: a miss only

            return model._skeleton()  # noqa: SLF001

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

        request_cache(self, 256)  # end to end (1080x1920) fp16 75 ms / 926 MB; 512 is 2 % faster for +200 MB

    def __call__(self, image: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Soft edge map `[B, H, W]` of `[B, 3, H, W]` RGB in `[0, 1]`."""
        import numpy as np  # noqa: PLC0415

        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.edges import _mlx  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_matting as mm  # noqa: PLC0415 - imports mlx

        x = mx.array(image)
        d = _mlx.to_detect(x, self.ctx.params.short_side)
        sides = self.mlx(d.transpose(0, 2, 3, 1))
        size = d.shape[2:]
        acc = sides[0][..., 0]
        for e in sides[1:]:
            acc = acc + mm.resize(e.transpose(0, 3, 1, 2), size)[:, 0]
        edge = mx.sigmoid(acc / len(sides))
        if self.ctx.params.safe:
            edge = _mlx.safe_step(edge)
        out = _mlx.to_input(edge, image.shape[2:]).astype(mx.float32)
        mx.eval(out)
        return {"edges": np.array(out)}


RUNNERS = {"portable_mlx": MlxPortable}
