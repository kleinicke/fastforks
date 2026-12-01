"""The EoMT variant parameters, torch-free."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Variant `params`.

    Attributes:
        arch: transformers class, `"EomtForUniversalSegmentation"` or `"EomtDinov3ForUniversalSegmentation"`.
        resize: Test-time resize rule (`fastforks.shared.seginfer.target_size`), `["eomt", 512]`.
        window: Side of the square windows (the training crop).
        res_scale: The residual stream is kept divided by this (exact, see the module docstring).
    """

    arch: str
    resize: tuple[str, int]
    window: int
    res_scale: float
