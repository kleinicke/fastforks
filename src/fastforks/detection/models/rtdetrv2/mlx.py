"""RT-DETRv2 on Apple MLX: the hand-written network (`detection._rtdetr_mlx`), NumPy in and out, no torch.

The runners of `model.py` (`RUNNERS["portable_mlx"]` there is this one) import torch; this module does not.
Torch is imported by the first, converting load of a variant (`real` reads the checkpoint into the torch network).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastforks.detection import _rtdetr_mlx_runner as base

from .arch import Params

if TYPE_CHECKING:
    from fastforks.detection._runner import Context

__all__ = ["RUNNERS", "MlxPortable"]


class MlxPortable(base.MlxPortable):
    """Apple MLX: the network written in MLX operations, float32 or float16 (float32 heads)."""

    Params = Params
    label = "RT-DETRv2"

    def real(self, ctx: Context) -> Any:  # noqa: ANN401 - a torch module
        """The PyTorch network with the checkpoint loaded (BatchNorm folded, RepVGG merged): float32, CPU."""
        from .net import load_network  # noqa: PLC0415 - torch

        return load_network(ctx)

    def skeleton(self, ctx: Context) -> Any:  # noqa: ANN401 - a torch module
        """The same network without weights."""
        from .net import RtDetr  # noqa: PLC0415 - torch

        return RtDetr(ctx.params).eval()

    def sources(self) -> tuple[Path, ...]:
        """The network and checkpoint conversion shape the cached arrays."""
        return (Path(__file__).with_name("net.py"),)


RUNNERS = {"portable_mlx": MlxPortable}
