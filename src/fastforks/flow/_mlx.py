"""The array runner of a flow family's MLX port: NumPy pairs in, NumPy flow out, no PyTorch.

A family's `mlx.py` subclasses `MlxFlow`, sets its `Params` and writes `build(ctx)`: the MLX network from the
conversion cache (`mlx_port.recorded`; the PyTorch network is built, lazily, only to fill the cache).
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from fastforks.flow._runner import Runner

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from typing import Any

    from fastforks.flow._runner import Context

__all__ = ["MlxFlow", "twin_context"]


def twin_context(ctx: Context) -> Context:
    """The context of the float32 CPU PyTorch twin that fills the conversion cache (a miss)."""
    import torch  # noqa: PLC0415 - a cache miss only

    return dataclasses.replace(ctx, dtype="float32", device=torch.device("cpu"))


class MlxFlow(Runner):
    """Apple MLX: the network written in MLX operations, one pair per call, on NumPy arrays.

    Class attributes:
        cache_mb: MLX buffer cache the network asks for; a mapping gives it per variant id (`"id:dtype"` for one
            dtype, `""` for the others).
    """

    arrays = "numpy"
    batch = 1
    dtypes = ("float32", "float16")
    cache_mb: ClassVar[int | Mapping[str, int]] = 0

    def __init__(self, ctx: Context) -> None:
        """Build the MLX network (`build`) and raise the buffer cache limit as `cache_mb` says."""
        super().__init__(ctx)
        cache = (
            self.cache_mb
            if isinstance(self.cache_mb, int)
            else self.cache_mb.get(
                f"{ctx.variant.id}:{ctx.dtype}", self.cache_mb.get(ctx.variant.id, self.cache_mb.get("", 0))
            )
        )
        if cache:
            from fastforks._core.mlx import request_cache  # noqa: PLC0415 - MLX only

            request_cache(self, cache)
        self.net = self.build(ctx)

    @staticmethod
    def from_state(ctx: Context, mlx_net: Any, make: Callable[[Any], Any]) -> Any:  # noqa: ANN401 - a module, a network
        """`make(state_dict)` through the conversion cache (a miss reads the checkpoint, else only its header)."""
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        path = ctx.weights()[0]
        return mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            make,
            real=lambda: twin_context(ctx).state_dict(),
            skeleton=lambda: mlx_port.header_skeleton(path),
            sources=mlx_net.SOURCES,
        )

    def build(self, ctx: Context) -> Any:  # noqa: ANN401 - the family's MLX network
        """The MLX network `net(image1, image2)` of `[1, 3, H, W]` `mx.array`s -> the flow `[1, 2, H, W]`."""
        raise NotImplementedError

    def __call__(  # ty: ignore[invalid-method-override] - an array runner
        self, image1: np.ndarray, image2: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Flow of a padded pair."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - MLX only

        out = self.net(mx.array(image1), mx.array(image2)).astype(mx.float32)
        mx.eval(out)
        return {"flow": np.array(out)}
