"""The degree-3 real SH basis of gsplat (`_eval_sh_bases_fast`), for PyTorch and NumPy (no import of either)."""

from __future__ import annotations

from typing import Any


def basis(x: Any, y: Any, z: Any, xp: Any) -> Any:  # noqa: ANN401 - tensors with `torch`, arrays with `numpy`
    """The basis of unit directions given by their components `[...]` -> `[..., 16]`; `xp`: `torch` or `numpy`."""
    z2 = z * z
    c1, s1 = x * x - y * y, 2 * x * y
    c2, s2 = x * c1 - y * s1, x * s1 + y * c1
    a, b, c = -0.48860251190292, -1.092548430592079 * z, -2.285228997322329 * z2 + 0.4570457994644658
    e = 1.445305721320277 * z
    return xp.stack(
        (
            xp.full_like(x, 0.2820947917738781),
            a * y, -a * z, a * x,
            0.5462742152960395 * s1, b * y, 0.9461746957575601 * z2 - 0.3153915652525201, b * x,
            0.5462742152960395 * c1,
            -0.5900435899266435 * s2, e * s1, c * y, z * (1.865881662950577 * z2 - 1.119528997770346), c * x, e * c1,
            -0.5900435899266435 * c2,
        ),
        -1,
    )  # fmt: skip
