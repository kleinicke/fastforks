"""TripoSR on Apple MLX: network, grid query, marching cubes and vertex colours without PyTorch, NumPy in and out.

The antialiased bilinear resize to the network size is `model.py`'s bit for bit (`shared.mlx_resize`), the marching
cubes `stereo.geometry.mesh_mlx` (the vertices and faces of `marching_cubes` bit for bit).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks.multiview._runner import Runner

from .params import SIZE, Params

if TYPE_CHECKING:
    from fastforks.multiview._runner import Context


class MlxPortable(Runner):
    """Apple MLX: network, grid query and vertex colours hand-written (`mlx_net`)."""

    arrays = "numpy"
    batch = None
    Params = Params
    dtypes = ("float32", "float16")
    min_views = 1
    max_views = 1
    module = Runner.module  # the MLX network is not exportable

    def __init__(self, ctx: Context) -> None:
        """The MLX network from the conversion cache (the first load converts the checkpoint's weights)."""
        super().__init__(ctx)
        from . import mlx_net  # noqa: PLC0415 - imports mlx

        self.mlx = mlx_net.Engine(ctx)

    def __call__(  # ty: ignore[invalid-method-override] - an array runner
        self,
        images: np.ndarray,
        intrinsics: None,  # noqa: ARG002 - unused input of the common signature
        cam_to_world: None,  # noqa: ARG002
        depth_range: None,  # noqa: ARG002
    ) -> dict[str, np.ndarray]:
        """Triplane `[1, 3, 40, 64, 64]` and the coloured mesh (`mesh/*`) of one `[1, 3, H, W]` image."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx
        from fastforks.shared import mlx_resize  # noqa: PLC0415 - imports mlx

        p = self.ctx.params
        x = mlx_resize.antialias_bilinear(mx.array(np.asarray(images, np.float32)), (SIZE, SIZE))
        mx.eval(x)
        planes = self.mlx.triplane(x)
        vertices, faces, colors = self.mlx.mesh(planes, p.resolution, p.threshold)
        return {
            "triplane": np.array(planes)[None],
            "mesh/vertices": vertices,
            "mesh/faces": faces,
            "mesh/colors": colors,
        }


RUNNERS = {"portable_mlx": MlxPortable}
