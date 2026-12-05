"""MLX in a `fork()`ed child: refused with an error, because it cannot work there.

Metal does not survive a fork: in a child of a process that had imported `mlx.core` (nothing needs to have run),
MLX segfaults or fails to create its events. No setting repairs that, so MLX loads and calls raise instead. Children
of processes that never imported `mlx.core` run MLX as usual. `import fastforks` imports this module, so the fork hook
is in place before any fork the library can learn of.
"""

from __future__ import annotations

import os
import sys

from fastforks._core.errors import BackendUnavailableError

mlx_lost = False
"""This process is a `fork()` child of one that had imported `mlx.core` (set by the at-fork hook)."""


def _mark() -> None:
    global mlx_lost  # noqa: PLW0603
    mlx_lost = "mlx.core" in sys.modules


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_mark)


def check_mlx(ref: str) -> None:
    """Raise `BackendUnavailableError` (naming the model `ref`) in a child that cannot use MLX."""
    if mlx_lost:
        msg = (
            f"{ref}: MLX cannot run in this process: it was made with fork() from a process that had imported "
            "mlx.core, and Metal does not survive a fork. Start workers with 'spawn' "
            "(multiprocessing.get_context('spawn'), or mp_context= of ProcessPoolExecutor) and load the model "
            "inside each worker"
        )
        raise BackendUnavailableError(msg)
