"""M-LSD on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks.edges._runner import Runner

from .params import Params

if TYPE_CHECKING:
    import numpy as np

    from fastforks.edges._runner import Context


class MlxPortable(Runner):
    """The network in MLX operations (`mlx_net`); the line decoding and drawing in NumPy (`_decode`)."""

    arrays = "numpy"
    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load folds the norms into the convolutions)."""
        super().__init__(ctx)
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        def skeleton() -> object:
            from .net import MobileV2_MLSD_Large  # noqa: PLC0415 - imports torch: a miss only

            return MobileV2_MLSD_Large()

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

        request_cache(self, 512 if ctx.dtype == "float16" else 256)  # e2e 1080x1920 sweep

    def __call__(self, image: np.ndarray) -> dict[str, np.ndarray | list[np.ndarray]]:  # ty: ignore[invalid-method-override] - an array runner
        """Line map `[B, H, W]` and segments (`B` x `[N, 4]`, input pixels) of `[B, 3, H, W]` RGB in `[0, 1]`."""
        import numpy as np  # noqa: PLC0415

        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.edges import _mlx  # noqa: PLC0415 - imports mlx

        from ._decode import decode, draw  # noqa: PLC0415

        p = self.ctx.params
        x = _mlx.to_detect(mx.array(image), p.short_side)
        hd, wd = x.shape[-2:]
        x = mx.concatenate((x, mx.ones_like(x[:, :1])), 1) / 127.5 - 1
        maps = self.mlx(x.transpose(0, 2, 3, 1))
        maps_np = np.array(maps.astype(mx.float32)).transpose(0, 3, 1, 2)
        seg, keep = decode(maps_np, p.thr_v, p.thr_d)
        edges = _mlx.to_input(mx.array(draw(np.trunc(seg).astype(np.int64), keep, hd, wd)), image.shape[2:])
        mx.eval(edges)
        scale = np.array([image.shape[-1] / wd, image.shape[-2] / hd], np.float64)
        scale = np.tile(scale, 2)
        lines = [(s[k] * scale).astype(np.float32) for s, k in zip(seg, keep, strict=True)]
        return {"edges": np.array(edges.astype(mx.float32)), "lines": lines}


RUNNERS = {"portable_mlx": MlxPortable}
