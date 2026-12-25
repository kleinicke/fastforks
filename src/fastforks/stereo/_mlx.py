"""The array runner of a stereo family's MLX port: NumPy pairs in, NumPy disparity out, no PyTorch.

A family's `mlx.py` subclasses `MlxStereo`, sets its `Params` and writes `build(ctx)`: the MLX network from the
conversion cache (`mlx_port.recorded`; the PyTorch network is built, lazily, only to fill the cache).
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from fastforks.stereo._runner import Runner

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Any

    from fastforks.stereo._runner import Context

__all__ = ["MlxStereo", "layout_tag", "twin_context"]


def twin_context(ctx: Context) -> Context:
    """The context of the float32 CPU PyTorch twin that fills the conversion cache (a miss)."""
    import torch  # noqa: PLC0415 - a cache miss only

    return dataclasses.replace(ctx, dtype="float32", device=torch.device("cpu"))


def layout_tag(layout: str, ctx: Context) -> str:
    """The conversion cache's tag of this load: what it stores depends on the option `max_disp`."""
    depth = ctx.params.max_disp
    return layout if depth == ctx.card.options["max_disp"] else f"{layout}-d{depth}"


class MlxStereo(Runner):
    """Apple MLX: the network written in MLX operations, one pair per call, on NumPy arrays.

    Class attributes:
        cache_mb: MLX buffer cache the network asks for (an iterative net re-allocates its large temporaries every
            step); a mapping gives it per variant id (key `""`: the others).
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
            else self.cache_mb.get(ctx.variant.id, self.cache_mb.get("", 0))
        )
        if cache:
            from fastforks._core.mlx import request_cache  # noqa: PLC0415 - MLX only

            request_cache(self, cache)
        self.net = self.build(ctx)

    def build(self, ctx: Context) -> Any:  # noqa: ANN401 - the family's MLX network
        """The MLX network `net(left, right)` of `[1, 3, H, W]` `mx.array`s -> the disparity `[1, H, W]`."""
        raise NotImplementedError

    def __call__(self, left: np.ndarray, right: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Disparity of a padded pair."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - MLX only

        out = self.net(mx.array(left), mx.array(right)).astype(mx.float32)
        mx.eval(out)
        return {"disparity": np.array(out)}
