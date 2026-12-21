"""CLIP and SigLIP 2 on Apple MLX, NumPy in and out: imports no torch on a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from fastforks._core.preprocess import mean_std
from fastforks.retrieval._runner import Runner

from .common import TEXT_BATCH, Params, Texts, crop_start

if TYPE_CHECKING:
    from fastforks.retrieval._runner import Context


class _MlxPortable(Texts, Runner):
    """Apple MLX (`device="mlx"`): both towers in MLX array operations (`mlx_net`), float32 or fp16.

    The resize, crop and normalisation run on the GPU as two matrix products (`fastforks.shared.mlx_resize.antialias`,
    torch's `F.interpolate(..., antialias=True)` to about 1e-6); the text tower reads its weights at the first
    `encode_text`.
    """

    Params = Params
    arrays = "numpy"
    batch = None
    dtypes = ("float32", "float16")
    text = True

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights; no PyTorch network is built."""
        super().__init__(ctx)
        from fastforks._core.mlx import request_cache  # noqa: PLC0415 - needs the mlx extra

        from . import mlx_net  # noqa: PLC0415

        self._tokenizer()
        self.engine = mlx_net.Engine(ctx)
        self.scale, self.bias = self.engine.scale, self.engine.bias
        norm = mean_std(ctx.io)
        if norm is None:
            msg = "image_text: the MLX runner normalises with a mean / std, the card has input = " + repr(ctx.io.input)
            raise ValueError(msg)
        self.norm = norm
        request_cache(self, 64)

    def _pixels(self, image: np.ndarray) -> Any:  # noqa: ANN401 - an mx.array
        from fastforks._core.mlx import mx  # noqa: PLC0415 - needs the mlx extra
        from fastforks.shared import mlx_resize  # noqa: PLC0415

        s = self.ctx.params.size
        h, w = image.shape[-2:]
        if self.sigmoid:
            size, mode = (s, s), "bilinear"
        else:
            short = min(h, w)
            size, mode = (max(s, int(s * h / short)), max(s, int(s * w / short))), "bicubic"
        u = mx.round(mx.array(image, dtype=mx.float32) * 255)
        x = mlx_resize.antialias(u, size, mode).round()
        if not self.sigmoid:  # centre crop
            top, left = (crop_start(side - s, open_clip=self.ctx.params.open_clip) for side in size)
            x = x[..., top : top + s, left : left + s]
        mean = mx.array(self.norm[0]).reshape(1, -1, 1, 1)
        std = mx.array(self.norm[1]).reshape(1, -1, 1, 1)
        return (mx.clip(x, 0, 255) / 255 - mean) / std

    def __call__(self, image: np.ndarray) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Descriptors `[B, dim]` float32 of a `[B, 3, H, W]` float32 RGB batch in `[0, 1]`."""
        from fastforks.retrieval._mlx import to_host  # noqa: PLC0415 - needs the mlx extra

        return {"descriptor": to_host(self.engine.image(self._pixels(image)))}

    def encode_text(self, texts: list[str]) -> np.ndarray:  # ty: ignore[invalid-method-override] - an array runner
        """Unit text embeddings `[N, dim]` float32 of `texts`."""
        from fastforks.retrieval._mlx import to_host  # noqa: PLC0415 - needs the mlx extra

        out = [
            to_host(self.engine.text(np.asarray(self.rows(texts[i : i + TEXT_BATCH]), dtype=np.int64)))
            for i in range(0, len(texts), TEXT_BATCH)
        ]
        return np.concatenate(out)


RUNNERS = {"portable_mlx": _MlxPortable}
