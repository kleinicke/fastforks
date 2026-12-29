"""The Mask2Former variant parameters, torch-free."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Variant `params`.

    Attributes:
        resize: Test-time resize rule (`fastforks.shared.seginfer.target_size`), e.g. `["short", 640, 2560]`.
        pad: The padded input's sides are multiples of this.
    """

    resize: tuple[str, int, int]
    pad: int
