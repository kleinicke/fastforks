"""Metric3D v2 on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.preprocess import mean_std
from fastforks.depth._runner import NoParams, Runner

from .params import CANONICAL_FOCAL, MAX_DEPTH, geometry

if TYPE_CHECKING:
    from fastforks.depth._runner import Context


class MlxPortable(Runner):
    """Apple MLX (`device="mlx"`): the DINOv2-reg ViT-L and the RAFT depth / normal decoder in MLX operations.

    NumPy in and out (`arrays`), no PyTorch network: the keep-ratio resize, normalisation and padding, `mlx_net.Engine`,
    then the crop, the upsampling and the intrinsics scale of `_restore`. The ViT and the GRU run in the run dtype; the
    depth expectation, the normals, the flow state and the convex upsampling are float32.
    """

    intrinsics = "optional"
    assumed_camera = "the canonical camera (focal length 1000 px at the network input)"
    dtypes = ("float32", "float16")
    arrays = "numpy"
    batch = None
    Params = NoParams
    cache_mb = 128

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights and build the MLX network."""
        super().__init__(ctx)
        from fastforks._core.mlx import converted, request_cache  # noqa: PLC0415 - needs the mlx extra

        from . import mlx_net  # noqa: PLC0415

        p32 = converted(
            ctx,
            mlx_net.LAYOUT,
            lambda: mlx_net.prepare(ctx.state_arrays(key="model_state_dict", strip="depth_model.")),
            dtype=ctx.dtype,
            fp32=mlx_net.fp32,
        )
        self.engine = mlx_net.Engine(p32, ctx.dtype)
        norm = mean_std(ctx.io)
        if norm is None:
            msg = f"metric3d: the MLX runner normalises with a mean / std, the card has {ctx.io.input!r}"
            raise ValueError(msg)
        self.norm = tuple(np.asarray(v, np.float32).reshape(1, 3, 1, 1) for v in norm)
        request_cache(self, self.cache_mb)

    def __call__(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self, image: np.ndarray, intrinsics: np.ndarray | None
    ) -> dict[str, np.ndarray]:
        """Metric depth, normals and confidence of a `[B, 3, H, W]` float32 batch."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - needs the mlx extra

        from . import mlx_net  # noqa: PLC0415

        h, w = image.shape[-2:]
        s, size, pad = geometry(h, w)
        mean, std = (mx.array(v) for v in self.norm)
        x = mlx_net.network_input(mx.array(image), size, pad, mean, std)
        m = mlx_net.restore(self.engine(x), (h, w), pad)
        d = m[..., 0]
        if intrinsics is not None:
            fx = mx.array(np.asarray(intrinsics, np.float32)[:, 0, 0] * np.float32(s) / np.float32(CANONICAL_FOCAL))
            d = d * fx[:, None, None]
        n = m[..., 2:]
        n = n / mx.sqrt(mx.sum(n * n, axis=-1, keepdims=True))
        out = {"depth": mx.clip(d, 0.0, MAX_DEPTH), "normals": n, "confidence": m[..., 1]}
        mx.eval(out)
        return {k: np.asarray(v) for k, v in out.items()}


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxPortable}
