"""ZipDepth on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.preprocess import mean_std
from fastforks.depth._runner import Runner

from .params import Params, network_size

if TYPE_CHECKING:
    from fastforks.depth._runner import Context

_MLX_CACHE_MB = 512  # fixed: MLX buffer cache while this runner is the active one


class Mlx(Runner):
    """The fused network written in MLX operations (`mlx_net`); resizing and normalising in MLX."""

    arrays = "numpy"
    dtypes = ("float32", "float16")
    batch = None
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
        super().__init__(ctx)
        from fastforks._core.mlx import request_cache  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        p = ctx.params
        norm = mean_std(ctx.io)
        if norm is None:
            msg = f"zipdepth: the MLX runner normalises with a mean / std, the card has {ctx.io.input!r}"
            raise ValueError(msg)
        self.norm = norm

        def skeleton() -> object:
            from .net import ZipDepth, fuse  # noqa: PLC0415 - imports torch: only without a stored structure

            return fuse(ZipDepth(list(p.dims), list(p.depths), p.dec_ch, p.half_dec_ch, unfold=p.unfold).eval())

        def real() -> object:
            from .model import _net  # noqa: PLC0415 - imports torch: a first conversion only

            return _net(ctx)

        self.net = mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda net: mlx_net.Network(net, ctx.dtype),
            real=real,
            skeleton=skeleton,
            sources=mlx_net.SOURCES,
        )
        request_cache(self, _MLX_CACHE_MB)

    def __call__(self, image: np.ndarray, intrinsics: np.ndarray | None) -> dict[str, np.ndarray]:  # noqa: ARG002 - unused  # ty: ignore[invalid-method-override] - an array runner
        """Relative inverse depth `[B, H, W]` of a `[B, 3, H, W]` batch."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.kernels.graph_mlx import ops  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_resize  # noqa: PLC0415 - imports mlx

        h, w = image.shape[-2:]
        size = network_size(h, w, self.ctx.params.short_side)
        x = mx.array(image).transpose(0, 2, 3, 1)
        if size != (h, w):  # one gather kernel: the dense matrices of a downscale took 31 of the call's 41 ms
            x = ops.bilinear_nhwc(x, size, (h / size[0], w / size[1]), align=False)
        mean, std = (mx.array(v, dtype=mx.float32) for v in self.norm)
        d = self.net((x - mean) / std)
        d = mlx_resize.bilinear_aligned(d[:, None].astype(mx.float32), (h, w))[:, 0]
        return {"inverse_depth": np.array(d)}


RUNNERS = {"portable_mlx": Mlx}
