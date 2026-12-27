"""Any2Full on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.preprocess import mean_std
from fastforks.depth._runner import Runner

from .params import Params, network_size

if TYPE_CHECKING:
    from fastforks.depth._runner import Context


class MlxPortable(Runner):
    """Apple MLX (`device="mlx"`): the DINOv2 ViT, the DPT head and the prompt stream in MLX operations.

    NumPy in and out (`arrays`): the prompt's resize and normalisation run in NumPy, the image resize (bicubic,
    `align_corners=True`, as dense matrices), the network, the least-squares fit and the output resize in MLX. Float32
    or fp16 (the depth embedding and the 1-channel output convolution stay float32).
    """

    dtypes = ("float32", "float16")
    arrays = "numpy"
    batch = None
    Params = Params
    prompt_depth = "required"
    prompt_sparse = True
    prompt_scale = True
    cache_mb = 128  # the default: 256 / 512 end to end changed warm by under 2 % (s, l, both dtypes) and raised nothing

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights and build the MLX network."""
        super().__init__(ctx)
        from fastforks._core.mlx import converted, request_cache  # noqa: PLC0415 - needs the mlx extra

        from . import mlx_net  # noqa: PLC0415

        arch = ctx.params.arch

        def build() -> dict[str, Any]:
            from .model import EXTRA  # noqa: PLC0415 - imports torch: a first conversion only

            return mlx_net.prepare(ctx.state_arrays(key="state_dict", extra=EXTRA), arch)

        p32 = converted(ctx, mlx_net.LAYOUT, build, dtype=ctx.dtype, fp32=mlx_net.fp32)
        self.engine = mlx_net.Engine(p32, arch, ctx.dtype)
        norm = mean_std(ctx.io)
        if norm is None:
            msg = f"any2full: the MLX runner normalises with a mean / std, the card has {ctx.io.input!r}"
            raise ValueError(msg)
        self.norm = tuple(np.asarray(v, np.float32).reshape(1, 3, 1, 1) for v in norm)
        request_cache(self, self.cache_mb)

    def __call__(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self,
        image: np.ndarray,
        _intrinsics: np.ndarray | None,
        prompt_depth: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Metric depth `[B, H, W]` of a `[B, 3, H, W]` float32 batch and its sparse depth maps `[B, 1, h, w]`."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - needs the mlx extra
        from fastforks.shared import mlx_resize  # noqa: PLC0415 - Metal kernels

        from . import mlx_net  # noqa: PLC0415

        size = network_size(*image.shape[-2:], self.ctx.params.short_side)
        x = mlx_net.image_input(mx.array(image), size, *self.norm)
        disp, dn = mlx_net.prepare_inputs(prompt_depth, size)
        depth = mlx_net.finish(self.engine(x, mx.array(dn)), mx.array(disp))
        if tuple(image.shape[-2:]) != size:
            depth = mlx_resize.bilinear_aligned(depth[:, None], image.shape[-2:])[:, 0]
        mx.eval(depth)
        return {"depth": np.asarray(depth)}


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxPortable}
