"""MiDaS v3.1 parameters and the network input size: torch-free (the MLX runner imports them)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MULTIPLE = 32  # fixed: the BEiT-L/512 input multiple, hard-coded upstream


@dataclass(frozen=True)
class Params:
    """Variant `params` + load options."""

    input_size: int  # target side of the "minimal" resize


def network_size(h: int, w: int, input_size: int) -> tuple[int, int]:
    """Upstream `Resize(keep_aspect_ratio=True, ensure_multiple_of=32, resize_method="minimal")` for `h x w`.

    A side that upstream rounds to 0 (aspect ratio above ~32) is `MULTIPLE` (stretched).
    """
    sh, sw = input_size / h, input_size / w
    s = sw if abs(1 - sw) < abs(1 - sh) else sh
    return (
        max(MULTIPLE, int(np.round(s * h / MULTIPLE)) * MULTIPLE),
        max(MULTIPLE, int(np.round(s * w / MULTIPLE)) * MULTIPLE),
    )
