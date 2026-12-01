"""ZoeDepth on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.errors import InputError
from fastforks.depth._runner import Runner

from .params import Params, network_size, pads

if TYPE_CHECKING:
    from fastforks.depth._runner import Context


class MlxPortable(Runner):
    """Apple MLX (`device="mlx"`): the MiDaS core and the metric heads in MLX operations.

    NumPy in and out (`arrays`), no PyTorch network: upstream's `infer` (reflect padding, flip pass, bilinear resize in,
    bicubic resize out) around `mlx_net.Engine`, every pass routed to its metric head on its own. The core runs in the
    run dtype, the heads in float32.
    """

    dtypes = ("float32", "float16")
    arrays = "numpy"
    batch = None
    Params = Params
    cache_mb = 128

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights and build the MLX network."""
        super().__init__(ctx)
        from fastforks._core.mlx import converted, request_cache  # noqa: PLC0415 - needs the mlx extra

        from . import mlx_net  # noqa: PLC0415

        p32 = converted(
            ctx,
            mlx_net.LAYOUT,
            lambda: mlx_net.prepare(ctx.state_arrays(key="model")),
            dtype=ctx.dtype,
            fp32=mlx_net.fp32,
        )
        self.engine = mlx_net.Engine(p32, ctx.dtype)
        request_cache(self, self.cache_mb)

    def __call__(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self,
        image: np.ndarray,
        intrinsics: np.ndarray | None,  # noqa: ARG002 - unused
    ) -> dict[str, np.ndarray]:
        """Metric depth `[B, H, W]` of a `[B, 3, H, W]` float32 batch (upstream `infer` with the flip pass)."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - needs the mlx extra
        from fastforks.shared import mlx_resize  # noqa: PLC0415 - Metal kernels

        params = self.ctx.params
        h, w = image.shape[-2:]
        ph, pw = pads(h, w) if params.pad_input else (0, 0)
        if ph >= h or pw >= w:
            msg = f"zoedepth: pad_input reflect-pads {ph} x {pw} px, needs sides of at least 5 px, got {(h, w)}"
            raise InputError(msg)
        x = np.pad(image, ((0, 0), (0, 0), (ph, ph), (pw, pw)), mode="reflect") if params.pad_input else image
        xs = np.concatenate([x, x[..., ::-1]]) if params.flip else x
        nw, nh = network_size(xs.shape[3], xs.shape[2])
        net_in = mlx_resize.bilinear_aligned(mx.array(np.ascontiguousarray(xs)), (nh, nw)) * 2 - 1
        d = self.engine(net_in)
        if d.shape[-2:] != x.shape[-2:]:
            d = mlx_resize.bicubic(d[:, None], x.shape[-2:])[:, 0]
        d = d[:, ph : d.shape[1] - ph, pw : d.shape[2] - pw]
        if params.flip:
            n = image.shape[0]
            d = (d[:n] + d[n:, :, ::-1]) / 2
        mx.eval(d)
        return {"depth": np.asarray(d)}


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxPortable}
