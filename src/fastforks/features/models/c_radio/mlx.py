"""C-RADIO on Apple MLX, NumPy in and out: imports no PyTorch from a warm conversion cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks.features._runner import Runner

from .params import Params

if TYPE_CHECKING:
    import numpy as np

    from fastforks.features._runner import Context


class MlxPortable(Runner):
    """C-RADIOv3 / v4 feature extraction written in MLX operations (`mlx_net`)."""

    arrays = "numpy"
    Params = Params
    batch = None

    def __init__(self, ctx: Context) -> None:
        """Build the MLX engine (the checkpoint is read, with PyTorch, only on a cache miss)."""
        super().__init__(ctx)
        from .mlx_net import engine  # noqa: PLC0415 - imports mlx

        self.engine = engine(ctx)
        self.num_layers, self.hidden_size = ctx.params.depth, ctx.params.embed_dim
        self.num_prefix_tokens = self.engine.prefix_tokens
        self.num_register_tokens = self.num_prefix_tokens - ctx.params.summary_tokens
        self.pooler_size = self.engine.summaries * self.hidden_size

    def __call__(self, image: np.ndarray, layers: tuple[int, ...]) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Feature tokens, ordered teacher summaries and the requested intermediate layers."""
        return self.engine(image, layers)


RUNNERS = {"portable_mlx": MlxPortable}
