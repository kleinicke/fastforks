"""MVSplat's spherical harmonics, for PyTorch tensors and NumPy arrays (no PyTorch imported)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["polynomials"]


def polynomials(d: Any, stack: Callable[..., Any]) -> list[Any]:  # noqa: ANN401 - tensors or arrays
    """`e3nn`'s real spherical harmonics of degrees 1-4 (component normalisation) of unit vectors `[..., 3]`.

    `d`: a tensor with `stack=torch.stack`, or a NumPy array with `np.stack`.
    """
    x, y, z = (d[..., n] for n in range(3))
    r2, r3, r5, r6, r7 = (math.sqrt(n) for n in (2, 3, 5, 6, 7))
    r14, r15, r21, r42, r70, r105, r168, r210 = (math.sqrt(n) for n in (14, 15, 21, 42, 70, 105, 168, 210))
    y2, x2z2 = y * y, x * x + z * z
    s2 = (r15 * x * z, r15 * x * y, r5 * (y2 - x2z2 / 2), r15 * y * z, r15 / 2 * (z * z - x * x))
    s3 = (
        r42 / 6 * (s2[0] * z + s2[4] * x),
        r7 * s2[0] * y,
        r168 / 8 * (4 * y2 - x2z2) * x,
        r7 / 2 * y * (2 * y2 - 3 * x2z2),
        r168 / 8 * z * (4 * y2 - x2z2),
        r7 * s2[4] * y,
        r42 / 6 * (s2[4] * z - s2[0] * x),
    )
    s4 = (
        3 / 4 * r2 * (s3[0] * z + s3[6] * x),
        3 / 4 * s3[0] * y + 3 / 8 * r6 * s3[1] * z + 3 / 8 * r6 * s3[5] * x,
        -3 / 56 * r14 * s3[0] * z + 3 / 14 * r21 * s3[1] * y + 3 / 56 * r210 * s3[2] * z + 3 / 56 * r210 * s3[4] * x
        + 3 / 56 * r14 * s3[6] * x,
        -3 / 56 * r42 * s3[1] * z + 3 / 28 * r105 * s3[2] * y + 3 / 28 * r70 * s3[3] * x + 3 / 56 * r42 * s3[5] * x,
        -3 / 28 * r42 * s3[2] * x + 3 / 7 * r7 * s3[3] * y - 3 / 28 * r42 * s3[4] * z,
        -3 / 56 * r42 * s3[1] * x + 3 / 28 * r70 * s3[3] * z + 3 / 28 * r105 * s3[4] * y - 3 / 56 * r42 * s3[5] * z,
        -3 / 56 * r14 * s3[0] * x - 3 / 56 * r210 * s3[2] * x + 3 / 56 * r210 * s3[4] * z + 3 / 14 * r21 * s3[5] * y
        - 3 / 56 * r14 * s3[6] * z,
        -3 / 8 * r6 * s3[1] * x + 3 / 8 * r6 * s3[5] * z + 3 / 4 * s3[6] * y,
        3 / 4 * r2 * (-s3[0] * x + s3[6] * z),
    )  # fmt: skip
    return [stack((r3 * x, r3 * y, r3 * z), -1), *(stack(s, -1) for s in (s2, s3, s4))]
