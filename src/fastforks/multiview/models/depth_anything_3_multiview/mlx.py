"""Depth Anything 3 on several views in Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.preprocess import mean_std
from fastforks.depth.models.depth_anything_3 import mlx as single
from fastforks.depth.models.depth_anything_3.params import _CONFIGS, _rename
from fastforks.multiview._mlx import invert, quaternion_matrices
from fastforks.multiview._runner import Runner

from .params import Params

if TYPE_CHECKING:
    from fastforks.multiview._runner import Context


class MlxPortable(Runner):
    """`mlx_net.Views` between the depth family's OpenCV-exact resize and `model.outputs` in NumPy.

    float32, or float16 with the output convolutions, the activations and the camera decoder in float32.
    """

    arrays = "numpy"
    batch = None
    per_view = True
    min_views = 1
    dtypes = ("float32", "float16")
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights and build the network."""
        super().__init__(ctx)
        from fastforks._core.mlx import converted  # noqa: PLC0415 - needs the mlx extra

        from . import mlx_net  # noqa: PLC0415

        norm = mean_std(ctx.io)
        assert norm is not None  # noqa: S101 - the card's input is "imagenet"
        self.norm = norm
        (cfg,) = _CONFIGS[ctx.params.arch]

        def build() -> dict:
            state = ctx.state_arrays(strip="model.")
            named = {}
            for k in list(state):
                v = state.pop(k)
                if (name := _rename(k, nested=False)) is not None:
                    named[name] = v
            return mlx_net.prepare(named, cfg)

        p32 = converted(ctx, mlx_net.LAYOUT, build, dtype=ctx.dtype, fp32=mlx_net.fp32)
        self.net = mlx_net.Views({k.removeprefix("main."): p32.pop(k) for k in list(p32)}, cfg, ctx.dtype)

    def __call__(  # ty: ignore[invalid-method-override] - an array runner
        self,
        images: np.ndarray,
        intrinsics: None,  # noqa: ARG002 - unused input of the common signature
        cam_to_world: None,  # noqa: ARG002
        depth_range: None,  # noqa: ARG002
    ) -> dict[str, np.ndarray]:
        """Depth and cameras of every view, in the frame of `images[0]`."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - imports mlx

        size = images.shape[-2:]
        maps = self.net(mx.array(single.prepared(images, self.ctx.params.long_side, self.norm)))
        depth, confidence, pose = (np.array(m) for m in maps)
        c2w = np.tile(np.eye(4, dtype=np.float32), (len(pose), 1, 1))
        c2w[:, :3, :3], c2w[:, :3, 3] = quaternion_matrices(pose[:, 3:7]), pose[:, :3]
        return {
            "depth": single._upsample(depth, size),  # noqa: SLF001 - the depth family's helpers
            "confidence": single._upsample(confidence, size),  # noqa: SLF001
            "intrinsics": single._fov_intrinsics(pose[:, 7:9], *size),  # noqa: SLF001
            "cam_to_world": invert(c2w[:1]) @ c2w,
        }


RUNNERS = {"portable_mlx": MlxPortable}
