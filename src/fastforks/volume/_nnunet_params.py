"""The load parameters and weight file layout of nnU-Net v2 runners (no torch: the MLX route reads them)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["Params", "weight_names"]

_FILES = ("plans.json", "dataset.json")


@dataclass(frozen=True)
class Params:
    """Card `[params]` + variant `params`.

    Attributes:
        parts: nnU-Net model folders (`<dataset>/<trainer>__<plans>__<configuration>`), merged in this order;
            `embedded`: the checkpoint files.
        folds: Folds to ensemble (`fold_<k>/<checkpoint>` in every part; ignored when `embedded`).
        step: Sliding-window step (fraction of the patch).
        mirror: Test-time mirroring along the axes the checkpoints allow.
        configuration: The plans configuration, or empty: the part name's last `__` field (nnU-Net's layout).
        checkpoint: Checkpoint file name in every fold folder.
        stream: Keep fold networks on the CPU between parts and stage one part per volume on CUDA.
        embedded: The parts are bare checkpoints; plans, dataset json and configuration come from their `init_args`.
    """

    parts: tuple[str, ...]
    folds: tuple[int | str, ...] = (0,)
    step: float = 0.5
    mirror: bool = True
    configuration: str = ""
    checkpoint: str = "checkpoint_final.pth"
    embedded: bool = False
    stream: bool = False


def weight_names(
    parts: Sequence[str],
    folds: Sequence[int | str],
    checkpoint: str = "checkpoint_final.pth",
    *,
    embedded: bool = False,
) -> list[str]:
    """The weight file names of a variant, in the order the runner reads them."""
    if embedded:
        return list(parts)
    return [f"{p}/{f}" for p in parts for f in (*_FILES, *(f"fold_{k}/{checkpoint}" for k in folds))]
