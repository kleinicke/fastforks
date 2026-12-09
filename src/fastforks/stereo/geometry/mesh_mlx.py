"""`mesh.marching_cubes` of a field held by Apple MLX, without torch: the same vertices and faces bit for bit.

A Metal kernel classifies the cubes, NumPy collects the active ones and builds the faces, MLX's GPU sort numbers the
crossed edges (the vertices, in the order of `torch.unique`), and the vertices are interpolated in NumPy float32 in
torch's order of operations.
"""

from __future__ import annotations

import numpy as np

from fastforks._core.errors import InputError
from fastforks._core.mlx import metal_kernel, mx
from fastforks.stereo.geometry.mesh import case_table, cube_edges

# `mesh._CORNERS`: bit `n` of a cube's case is set where corner `n` is above the level
_CASES = metal_kernel(
    name="marching_cases",
    input_names=["field", "level"],
    output_names=["case_", "active"],
    source="""
    const uint a = thread_position_in_grid.z, b = thread_position_in_grid.y, c = thread_position_in_grid.x;
    const uint n1 = field_shape[1], n2 = field_shape[2];
    const uint s0 = n1 * n2, s1 = n2;
    const uint at = a * s0 + b * s1 + c;
    const float l = level[0];
    uint k = uint(field[at] > l);
    k |= uint(field[at + s0] > l) << 1;
    k |= uint(field[at + s0 + s1] > l) << 2;
    k |= uint(field[at + s1] > l) << 3;
    k |= uint(field[at + 1] > l) << 4;
    k |= uint(field[at + s0 + 1] > l) << 5;
    k |= uint(field[at + s0 + s1 + 1] > l) << 6;
    k |= uint(field[at + s1 + 1] > l) << 7;
    const uint out = (a * (n1 - 1) + b) * (n2 - 1) + c;
    case_[out] = uint8_t(k);
    active[out] = k != 0 && k != 255;
""",
)


def marching_cubes(
    field: mx.array, level: float, spacing: tuple[float, ...], origin: tuple[float, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """`marching_cubes(field, level, spacing=spacing, origin=origin)` as `(vertices [V, 3], faces [F, 3])` arrays.

    Args:
        field: `[A0, A1, A2]` float32 samples, at least 2 per axis, contiguous.
        level: Iso-value; samples above it are inside.
        spacing: Grid step along each axis.
        origin: Position of sample `[0, 0, 0]`.

    Returns:
        float32 vertices and int64 faces (both empty if the field never crosses the level).

    Raises:
        InputError: NaN / inf samples.
    """
    n0, n1, n2 = field.shape
    if not bool(mx.all(mx.isfinite(field))):
        msg = "the field has NaN / inf samples (in the mask): fill them or pass mask= (the valid samples)"
        raise InputError(msg)
    cubes = (n0 - 1, n1 - 1, n2 - 1)
    case, active = _CASES(
        inputs=[field, mx.array([level], mx.float32)],
        grid=(cubes[2], cubes[1], cubes[0]),
        threadgroup=(min(cubes[2], 256), 1, 1),
        output_shapes=[(cubes[0] * cubes[1] * cubes[2],)] * 2,
        output_dtypes=[mx.uint8, mx.bool_],
    )
    mx.eval(case, active)
    at = np.flatnonzero(np.array(active, copy=False))
    if not len(at):
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int64)
    tris = case_table()[np.array(case, copy=False)[at]]  # [N, T, 3]
    del case, active
    i, j, k = np.unravel_index(at, cubes)
    base = (i * n1 + j) * n2 + k  # the cube origins in the field
    cube, slot = np.nonzero(tris[..., 0] >= 0)
    which = tris[cube, slot]  # [F, 3] cube-local edges
    lo, axis = cube_edges()
    edge = ((lo[:, 0] * n1 + lo[:, 1]) * n2 + lo[:, 2]) * 3 + axis
    keys, faces = _unique(base[cube, None] * 3 + edge[which])
    flat, axis = keys // 3, keys % 3
    stride = np.array((n1 * n2, n2, 1))[axis]
    flat_field = field.reshape(-1)
    f0, f1 = (np.array(flat_field[mx.array(e.astype(np.int32))]) for e in (flat, flat + stride))
    p = np.stack(np.unravel_index(flat, (n0, n1, n2)), axis=1).astype(np.float32)  # lower end of each crossed edge
    t = np.clip((np.float32(level) - f0) / (f1 - f0), 0, 1)[:, None]
    p += t * np.eye(3, dtype=np.float32)[axis]
    return p * np.array(spacing, np.float32) + np.array(origin, np.float32), faces


def _unique(key: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`np.unique(key, return_inverse=True)` of non-negative int64 (inverse shaped like `key`), sorted on the GPU."""
    bits = key.size.bit_length()
    if int(key.max()) >= 1 << (63 - bits):  # beyond any grid that fits in memory
        keys, inverse = np.unique(key, return_inverse=True)
        return keys, inverse.reshape(key.shape)
    packed = mx.sort((mx.array(key.reshape(-1)) << bits) | mx.arange(key.size, dtype=mx.int64))
    packed = np.array(packed, copy=False)
    ordered, position = packed >> bits, packed & ((1 << bits) - 1)
    first = np.ones(key.size, np.bool_)
    first[1:] = ordered[1:] != ordered[:-1]
    inverse = np.empty(key.size, np.int64)
    inverse[position] = np.cumsum(first) - 1
    return ordered[first], inverse.reshape(key.shape)
