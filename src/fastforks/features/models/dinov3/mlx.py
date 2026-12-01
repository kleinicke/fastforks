"""DINOv3 on Apple MLX, NumPy in and out: imports no torch (the RoPE tables are `config.rope_table_host`)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fastforks.features._runner import Runner

from .config import CONFIGS, REGISTERS
from .params import Params

if TYPE_CHECKING:
    import numpy as np

    from fastforks.features._runner import Context


class MlxPortable(Runner):
    """Apple MLX (`device="mlx"`): the network in MLX array operations (`mlx_net`), float32 or fp16."""

    arrays = "numpy"
    batch = None
    Params = Params

    def __init__(self, ctx: Context) -> None:
        """Convert or read the cached weights and build the MLX network."""
        super().__init__(ctx)
        from . import mlx_net  # noqa: PLC0415 - needs the mlx extra

        self.engine = mlx_net.Engine(ctx)
        cfg = CONFIGS[ctx.params.arch]
        self.hidden_size, self.num_layers = cfg.hidden_size, cfg.num_layers
        self.num_prefix_tokens, self.num_register_tokens = 1 + REGISTERS, REGISTERS

    def __call__(self, image: np.ndarray, layers: tuple[int, ...]) -> dict[str, np.ndarray]:  # ty: ignore[invalid-method-override] - an array runner
        """Features of a resized, normalised `[B, 3, H, W]` float32 batch."""
        import numpy as np  # noqa: PLC0415

        last, hs = self.engine(image, layers)
        out = {"last_hidden_state": last, "pooler_output": last[:, 0]}
        if hs:
            out["hidden_states"] = np.stack(hs, 1)
        return out


RUNNERS = {"portable_mlx": MlxPortable}
