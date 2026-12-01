"""Metric3D v2 constants and the input geometry: torch-free (the MLX runner imports them)."""

from __future__ import annotations

INPUT = (616, 1064)  # fixed: config data_basic.vit_size (multiples of 28)
CANONICAL_FOCAL = 1000.0  # fixed: config data_basic.canonical_space.focal_length
MAX_DEPTH = 300.0  # fixed: hubconf clamp


def geometry(h: int, w: int) -> tuple[float, tuple[int, int], tuple[int, int, int, int]]:
    """Resize factor, resized size and padding (top, bottom, left, right) of an `h x w` input (upstream formulas)."""
    s = min(INPUT[0] / h, INPUT[1] / w)
    rh, rw = int(h * s), int(w * s)
    ph, pw = INPUT[0] - rh, INPUT[1] - rw
    return s, (rh, rw), (ph // 2, ph - ph // 2, pw // 2, pw - pw // 2)
