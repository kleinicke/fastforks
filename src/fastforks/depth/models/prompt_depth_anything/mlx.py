"""Prompt Depth Anything on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.preprocess import mean_std
from fastforks.depth._runner import Runner

from .params import EPS, Params, network_size

if TYPE_CHECKING:
    from fastforks._core.mlx import mx
    from fastforks.depth._runner import Context


class MlxPortable(Runner):
    """Apple MLX (`device="mlx"`): the DINOv2 ViT, the DPT head and the prompt branches in MLX operations.

    NumPy in and out (`arrays`), no PyTorch network: the image resize (OpenCV's area weights), the prompt's min / max
    scaling and the output resize run in MLX and NumPy. Float32 or fp16 (fp32 output convolution).
    """

    dtypes = ("float32", "float16")
    arrays = "numpy"
    batch = None
    Params = Params
    prompt_depth = "required"
    cache_mb = 128  # swept 128/256/512/1024: warm within 4 % (s) or flat (l), peak 15-30 % lower than at 1024

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights and build the MLX network."""
        super().__init__(ctx)
        from fastforks._core.mlx import converted, request_cache  # noqa: PLC0415 - needs the mlx extra
        from fastforks.shared.depth_anything_v2 import mlx_net as dav2  # noqa: PLC0415

        from . import mlx_net  # noqa: PLC0415

        def build() -> dict[str, Any]:
            sd = ctx.state_arrays(key="state_dict", strip="pipeline.")
            return mlx_net.prepare(sd)

        p32 = converted(ctx, mlx_net.LAYOUT, build, dtype=ctx.dtype, fp32=dav2.fp32)
        self.engine = mlx_net.Engine(p32, ctx.params.arch, ctx.dtype)
        norm = mean_std(ctx.io)
        if norm is None:
            msg = f"prompt_depth_anything: the MLX runner normalises with a mean / std, the card has {ctx.io.input!r}"
            raise ValueError(msg)
        self.norm = tuple(np.asarray(v, np.float32).reshape(1, 3, 1, 1) for v in norm)
        request_cache(self, self.cache_mb)

    def _image(self, image: np.ndarray, size: tuple[int, int]) -> mx.array:
        """`[B, 3, H, W]` float32 in `[0, 1]` -> the normalised network input (`_resize` and `scale`)."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - needs the mlx extra
        from fastforks.shared import mlx_resize  # noqa: PLC0415 - Metal kernels

        from . import mlx_net  # noqa: PLC0415

        x = mx.array(image)
        mean, std = self.norm
        if size[0] > image.shape[-2] or size[1] > image.shape[-1]:  # the odd up-rounding: bicubic
            return mlx_resize.bicubic(x, size, mean.ravel().tolist(), std.ravel().tolist())
        if tuple(image.shape[-2:]) != size:
            x = mlx_net.area(x, *size)
        return (x - mx.array(mean)) / mx.array(std)

    def __call__(  # ty: ignore[invalid-method-override] - an array runner: NumPy in and out
        self,
        image: np.ndarray,
        _intrinsics: np.ndarray | None,
        prompt_depth: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Metric depth `[B, H, W]` of a `[B, 3, H, W]` float32 batch and its depth prompts `[B, 1, h, w]`."""
        from fastforks._core.mlx import mx  # noqa: PLC0415 - needs the mlx extra

        from . import mlx_net  # noqa: PLC0415

        x = self._image(image, network_size(*image.shape[-2:], self.ctx.params.max_size))
        lo = prompt_depth.min(axis=(1, 2, 3), keepdims=True)
        span = np.maximum(prompt_depth.max(axis=(1, 2, 3), keepdims=True) - lo, np.float32(EPS))
        prompt = mx.array(((prompt_depth - lo) / span).transpose(0, 2, 3, 1))
        d = self.engine(x, prompt) * mx.array(span[:, 0]) + mx.array(lo[:, 0])
        d = mlx_net.bilinear(d[..., None], *image.shape[-2:])[..., 0]
        mx.eval(d)
        return {"depth": np.asarray(d)}


RUNNERS = {"portable_mlx": MlxPortable, "kernels_mlx": MlxPortable}
