"""FlowFormer on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks.flow._mlx import MlxFlow

from .params import Params
from .tiles import tiled

if TYPE_CHECKING:
    import numpy as np

    from fastforks.flow._runner import Context


class MlxPortable(MlxFlow):
    """The network in MLX operations (`mlx_net`), one pair per call, large images in tiles."""

    Params = Params
    cache_mb = 128

    def build(self, ctx: Context) -> object:
        """The MLX network from the conversion cache (the checkpoint only on a miss)."""
        from . import mlx_net  # noqa: PLC0415 - imports mlx

        return self.from_state(ctx, mlx_net, lambda sd: mlx_net.MlxFlowFormer(sd, ctx.dtype, ctx.params.iters))

    def __call__(self, image1: np.ndarray, image2: np.ndarray) -> dict[str, np.ndarray]:
        """Flow of a padded pair."""
        return {"flow": tiled(lambda a, b: super(MlxPortable, self).__call__(a, b)["flow"], image1, image2)}


RUNNERS = {"portable_mlx": MlxPortable}
