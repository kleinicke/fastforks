"""The MLX run dtype while a PyTorch twin is built (torch-free: a hand-written MLX family reads it without torch)."""

from __future__ import annotations

import contextvars
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fastforks._core.runner import Context

__all__ = ["RUN_DTYPE", "run_dtype", "twin_dtype"]

RUN_DTYPE: contextvars.ContextVar[str | None] = contextvars.ContextVar("mlx_run_dtype", default=None)


def run_dtype(ctx: Context) -> str:
    """The dtype the network runs in: while an MLX runner builds its float32 PyTorch twin, the MLX run dtype.

    A runner that rescales weights for float16 (to keep activations finite) asks this instead of `ctx.dtype`.
    """
    return RUN_DTYPE.get() or ctx.dtype


def twin_dtype() -> str | None:
    """The MLX run dtype while an MLX runner builds its PyTorch twin, else None.

    A runner whose checkpoint is float16 can keep it as it is for a float16 replay (the twin's weights then stay the
    memory-mapped checkpoint: no float32 copy) by building its float16 graph instead of the float32 one.
    """
    return RUN_DTYPE.get()
