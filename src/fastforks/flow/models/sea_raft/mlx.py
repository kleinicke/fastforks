"""SEA-RAFT on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np

from fastforks.flow._mlx import MlxFlow, twin_context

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
    """The network in MLX operations (`mlx_net`), one pair per call; the card's `scale` as upstream's."""

    Params = Params
    cache_mb: ClassVar[dict[str, int]] = {"sea-raft-m-spring": 512, "sea-raft-s-spring": 512, "": 1024}

    def __init__(self, ctx: Context) -> None:
        """Check the card's `scale`, then build the network."""
        if ctx.params.scale not in (0, -1):
            msg = f"{ctx.variant.ref}: card scale must be 0 or -1, not {ctx.params.scale!r}"
            raise ValueError(msg)
        super().__init__(ctx)

    def build(self, ctx: Context) -> object:
        """The MLX network from the conversion cache (the PyTorch network and checkpoint only on a miss)."""
        from fastforks.shared import mlx_port  # noqa: PLC0415 - imports mlx

        from . import mlx_net  # noqa: PLC0415 - imports mlx

        def real() -> object:
            from fastforks._core.checkpoint import check_fits  # noqa: PLC0415 - torch: a miss only

            from .model import _net  # noqa: PLC0415

            net = _net(ctx.params.size)
            sd = twin_context(ctx).state_dict()
            check_fits(net.state_dict(), sd, f"{ctx.variant.ref} checkpoint")
            net.load_state_dict(sd)
            return net.eval()

        def skeleton() -> object:
            from .model import _net  # noqa: PLC0415 - torch: a miss only

            return _net(ctx.params.size).eval()

        return mlx_port.recorded(
            ctx,
            mlx_net.LAYOUT,
            lambda net: mlx_net.MlxSEARAFT(net, ctx.dtype, ctx.params.iters),
            real=real,
            skeleton=skeleton,
            sources=mlx_net.SOURCES,
        )

    def resize(self, x: np.ndarray) -> np.ndarray:  # ty: ignore[invalid-method-override]
        """Halve the pair (bilinear) when the card says `scale = -1`."""
        if self.ctx.params.scale == 0:
            return x
        return _bilinear(x, (x.shape[-2] // 2, x.shape[-1] // 2))

    def restore(self, flow: np.ndarray, size: tuple[int, int]) -> np.ndarray:  # ty: ignore[invalid-method-override]
        """Upsample the half-resolution flow (bilinear) and double it; an odd size repeats the last row / column."""
        if self.ctx.params.scale == 0:
            return flow
        up = _bilinear(flow, (2 * flow.shape[-2], 2 * flow.shape[-1])) * np.float32(2.0)
        pad = ((0, 0), (0, 0), (0, size[0] - up.shape[-2]), (0, size[1] - up.shape[-1]))
        return np.pad(up, pad, mode="edge")


RUNNERS = {"portable_mlx": MlxPortable}
