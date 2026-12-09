"""The degree-2 spherical-harmonics polynomials of DepthSplat, for torch and NumPy (this module imports neither)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["degree2"]


def degree2(d: Any, stack: Callable[..., Any]) -> Any:  # noqa: ANN401 - torch tensors or NumPy arrays
    """`e3nn` degree-2 real spherical harmonics (component normalisation) of unit vectors `[..., 3]` -> `[..., 5]`."""
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    s15, s5 = math.sqrt(15), math.sqrt(5)
    return stack(
        (s15 * x * z, s15 * x * y, s5 * (y * y - (x * x + z * z) / 2), s15 * y * z, s15 / 2 * (z * z - x * x)), -1
    )
