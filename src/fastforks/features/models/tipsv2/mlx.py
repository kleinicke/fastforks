"""TIPSv2 on Apple MLX, NumPy in and out: imports no torch (the position table is `mlx_resize`'s, not torch's)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks.features._runner import Runner

from .params import Params

if TYPE_CHECKING:
    import numpy as np

    from fastforks.features._runner import Context


class MlxPortable(Runner):
    """Apple MLX (`device="mlx"`): `mlx_net` (DINOv2, a register token, bilinear position table), float32 or fp16."""

    arrays = "numpy"
    batch = None
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights and build the MLX network."""
        super().__init__(ctx)
        from . import mlx_net  # noqa: PLC0415 - needs the mlx extra

        self.engine = mlx_net.Engine(ctx)
        self.hidden_size, self.num_layers = self.engine.hidden_size, self.engine.depth
        self.num_register_tokens = self.engine.registers
        self.num_prefix_tokens = 1 + self.engine.registers

    def __call__(self, image: np.ndarray, layers: tuple[int, ...]) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Features of a resized, normalised `[B, 3, H, W]` float32 batch."""
        import numpy as np  # noqa: PLC0415

        last, hs = self.engine(image, layers)
        out = {"last_hidden_state": last, "pooler_output": last[:, 0]}
        if layers:
            out["hidden_states"] = np.stack(hs, 1)
        return out


RUNNERS = {"portable_mlx": MlxPortable}
