"""V-JEPA 2 on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks.features._runner import Runner

from .params import Params

if TYPE_CHECKING:
    from fastforks.features._runner import Context

_TUBELET = 2  # fixed: frames per token


class MlxPortable(Runner):
    """The encoder written in MLX array operations (`mlx_net`), float32 or fp16."""

    arrays = "numpy"
    batch = None
    Params = Params
    video = True
    tubelet = _TUBELET
    num_prefix_tokens = 0

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights and build the MLX network."""
        super().__init__(ctx)
        from . import mlx_net  # noqa: PLC0415 - imports mlx

        self.engine = mlx_net.Engine(ctx)
        self.hidden_size, self.num_layers = ctx.params.hidden, ctx.params.depth

    def __call__(self, image: np.ndarray, layers: tuple[int, ...]) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Features of a resized, normalised image batch `[B, 3, h, w]` or clip batch `[B, T, 3, h, w]`."""
        last, hs = self.engine(image, layers)
        out = {"last_hidden_state": last, "pooler_output": last.mean(1)}
        if hs:
            out["hidden_states"] = np.stack(hs, 1)
        return out


RUNNERS = {"portable_mlx": MlxPortable}
