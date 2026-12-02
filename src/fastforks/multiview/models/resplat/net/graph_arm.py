"""The graph arm of the MLX A/B (`FASTFORKS_MLX_GRAPH=1`): the exported-graph encoder with the hand refinement.

The encoder (`Net.encode`) runs as the translated torch graph (`mlx_wrap.port`); the refinement is the hand
`mlx_refine.Refine` behind a torch <-> mx adapter. This module imports torch and is not on the hand path.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from fastforks._core.mlx import to_mx, to_torch
from fastforks.shared import mlx_flow as mf

from . import mlx_refine

if TYPE_CHECKING:
    from fastforks.multiview._runner import Context

__all__ = ["install"]


def _register() -> None:
    """The encoder's exported `fastforks::resplat_knn` (`point_transformer.knn_op`) lowers to `mlx_refine.knn`."""
    from fastforks.shared.mlx_graph import OPS  # noqa: PLC0415 - the MLX graph translator

    from . import point_transformer  # noqa: F401, PLC0415 - registers the op

    OPS[torch.ops.fastforks.resplat_knn.default] = mlx_refine.knn


class _Refine:
    """`Net.refine`'s call on torch tensors, running the hand `Refine`."""

    def __init__(self, ctx: Context) -> None:
        sd = {k.removeprefix("encoder."): v for k, v in ctx.state_dict(key="state_dict").items()}
        p = ctx.params
        self.refine = mlx_refine.Refine(
            sd, mf.DTYPES[ctx.dtype], latent=p.latent, m=p.gaussians_per_point, same_points=p.same_points
        )

    def __call__(
        self,
        g: dict[str, torch.Tensor],
        images: torch.Tensor,
        k: torch.Tensor,
        c2w: torch.Tensor,
        near: float,
        far: float,
        steps: int,
    ) -> dict[str, torch.Tensor]:
        mf.options(half_wino_f32=False)
        arrays: dict[str, Any] = {"condition": to_mx(g["condition"].float().permute(0, 2, 3, 1))}
        arrays.update({n: to_mx(g[n].float()) for n in ("means", "scales", "rotations", "opacities", "harmonics")})
        out = self.refine(
            arrays,
            to_mx(images.float().permute(0, 2, 3, 1)),
            k.detach().float().cpu().numpy(),
            c2w.detach().float().cpu().numpy(),
            float(near),
            float(far),
            steps,
        )
        return {n: to_torch(a) for n, a in out.items()}


def install(net: Any, ctx: Context) -> None:  # noqa: ANN401 - the exported net module
    """Route `net.refine` through the hand refinement (the translated graph runs `encode`)."""
    _register()
    object.__setattr__(net, "refine", _Refine(ctx))
