"""CLIP / SigLIP 2 / Perception Encoder features on Apple MLX, NumPy in and out: imports no torch on a warm cache.

An array runner (`Runner.arrays = "numpy"`) over `mlx_features.Engine`: CLIP / SigLIP 2 ViTs (absolute position table,
cls token or attention pool) and the Perception Encoder Evas (plus 2D RoPE), written by hand, so the first call only
compiles. A family's `mlx.py` is `RUNNERS = {"portable_mlx": MlxPortable}` (or a subclass with its own `Params`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.deferred_init import twin_wanted
from fastforks.features._runner import Runner

from .features_params import Params

if TYPE_CHECKING:
    from fastforks.features._runner import Context

__all__ = ["MlxPortable"]


class MlxPortable(Runner):
    """Apple MLX (`device="mlx"`): the network in MLX array operations (`mlx_features`), float32 or fp16."""

    arrays = "numpy"
    batch = None
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights and build the MLX network."""
        super().__init__(ctx)
        from .mlx_features import Engine  # noqa: PLC0415 - needs the mlx extra

        token = twin_wanted.set(True)  # a conversion builds the twin lazily (`libnet.build`); a cache hit builds none
        try:
            self.engine = Engine(ctx)
        finally:
            twin_wanted.reset(token)
        cfg = self.engine.cfg
        self.hidden_size, self.num_layers = cfg.hidden_size, cfg.depth
        self.num_prefix_tokens, self.num_register_tokens = int(cfg.cls), 0

    def __call__(self, image: np.ndarray, layers: tuple[int, ...]) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Features of a resized, normalised `[B, 3, H, W]` float32 batch."""
        last, pooled, *hs = self.engine(image, layers)
        out = {"last_hidden_state": last, "pooler_output": pooled}
        if layers:
            out["hidden_states"] = np.stack(hs, 1)
        return out
