"""MEMFOF on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np

from fastforks.flow._mlx import MlxFlow

from .params import Params

if TYPE_CHECKING:
    from fastforks.flow._runner import Context


def _bilinear(x: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """`F.interpolate(x, size, mode="bilinear", align_corners=False)` of an NCHW array, as two matrix products."""
    from fastforks.shared.mlx_bilinear import _taps  # noqa: PLC0415 - the matrices of the MLX resize

    h, w = x.shape[-2:]
    rows, cols = _taps(h, size[0], align_corners=False), _taps(w, size[1], align_corners=False)
    return np.einsum("oh,nchw,pw->ncop", rows, x.astype(np.float32), cols, optimize=True).astype(np.float32)


class MlxPortable(MlxFlow):
    """The network in MLX operations (`mlx_net`), one pair per call; the card's `scale` as `scale_and_forward_flow`."""

    Params = Params
    cache_mb: ClassVar[dict[str, int]] = {"": 512, "memfof-kitti": 256, "memfof-sintel": 256}

    def __init__(self, ctx: Context) -> None:
        """Check the card's `scale`, then build the network."""
        if ctx.params.scale not in (0, 1):
            msg = f"{ctx.variant.ref}: card scale must be 0 or 1, not {ctx.params.scale!r}"
            raise ValueError(msg)
        super().__init__(ctx)

    def build(self, ctx: Context) -> object:
        """The MLX network from the conversion cache (the checkpoint only on a miss)."""
        from . import mlx_net  # noqa: PLC0415 - imports mlx

        return self.from_state(ctx, mlx_net, lambda sd: mlx_net.MlxMEMFOF(sd, ctx.dtype, ctx.params.iters))

    def resize(self, x: np.ndarray) -> np.ndarray:  # ty: ignore[invalid-method-override]
        """Double the pair (bilinear) when the card says `scale = 1`."""
        if self.ctx.params.scale == 0:
            return x
        return _bilinear(x, (2 * x.shape[-2], 2 * x.shape[-1]))

    def restore(self, flow: np.ndarray, size: tuple[int, int]) -> np.ndarray:  # ty: ignore[invalid-method-override]  # noqa: ARG002
        """Halve the flow field (bilinear) and its values when the card says `scale = 1`."""
        if self.ctx.params.scale == 0:
            return flow
        return _bilinear(flow, (flow.shape[-2] // 2, flow.shape[-1] // 2)) * np.float32(0.5)


RUNNERS = {"portable_mlx": MlxPortable}
