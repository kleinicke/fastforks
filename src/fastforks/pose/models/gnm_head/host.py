"""GNM Head's host steps in NumPy, no torch: how the mesh is drawn, and the MLX runner's camera and skinning."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from fastforks.pose._render import COLOR
from fastforks.pose.models.gnm_landmarks.params import DEFAULT_FOV, VERTICES

if TYPE_CHECKING:
    from pathlib import Path

# colour of the head's parts against the skin's: factor and offset (Google's viewer)
_PARTS = {
    "scleras": (0.6, 0.4),
    "irises": (0.6, 0.0),
    "gums": (0.7, 0.0),
    "teeth": (0.6, 0.4),
    "tongue": (0.7, 0.0),
    "mouth_sock": (0.7, 0.0),
}
_LINE = 5e-5  # metres: half the width of the lines along the edges of the skin's quads
PARENTS = (-1, 0, 1, 1)  # fixed: architecture (neck, head, left eye, right eye)
_EPS = np.float32(1e-7)


def look(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`MeshLook`'s fields of the head as Google draws it: blue with lighter eyes and teeth, quad edges, no cornea."""
    with np.load(path, allow_pickle=False) as z:
        names = [str(n) for n in z["vertex_group_names"]]
        groups, quads, triangles = z["vertex_groups"] > 0, z["quads"].astype(np.int64), z["triangles"].astype(np.int64)
    colors = np.tile(np.array(COLOR, np.float32), (VERTICES, 1))
    for name, (factor, offset) in _PARTS.items():
        part = groups[names.index(name)]
        colors[part] = colors[part] * factor + offset

    def key(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.minimum(a, b) * VERTICES + np.maximum(a, b)

    drawn = triangles[~groups[names.index("eye_exteriors")][triangles].any(1)]
    skin = groups[names.index("skin_exterior")][drawn].all(1, keepdims=True)
    edges = np.isin(key(np.roll(drawn, -1, 1), np.roll(drawn, 1, 1)), key(quads, np.roll(quads, -1, 1)))
    lines = np.where(edges & skin, _LINE, 0).astype(np.float32)
    return drawn, colors, lines


def default_camera(height: int, width: int) -> np.ndarray:
    """`[3, 3]` upstream's guess for a photo without a camera: 60 degrees over the diagonal, centred."""
    f = math.hypot(width, height) / (2 * math.tan(math.radians(DEFAULT_FOV) / 2))
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], np.float32)


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.sqrt((x * x).sum(-1, keepdims=True)), _EPS)


def rotations(x: np.ndarray) -> np.ndarray:
    """6D rotations `[B, J * 6]` -> `[B, J, 3, 3]`, as `model._rotations`."""
    six = x.reshape(len(x), -1, 6)
    first = _unit(six[..., :3])
    last = _unit(np.cross(first, six[..., 3:]))
    return np.stack((first, np.cross(last, first), last), -1)


def skinning(turns: np.ndarray, joints: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The joints' rotations `[P, 4, 3, 3]`, places and shifts `[P, 4, 3]` in the head's coordinates.

    From the rotations relative to the parent joint `[P, 4, 3, 3]` and the joints at rest `[P, 4, 3]`.
    """
    turn, place = [turns[:, 0]], [joints[:, 0]]
    for j, parent in enumerate(PARENTS[1:], 1):
        turn.append(turn[parent] @ turns[:, j])
        place.append(place[parent] + (turn[parent] @ (joints[:, j] - joints[:, parent])[..., None])[..., 0])
    turned, placed = np.stack(turn, 1), np.stack(place, 1)
    return turned, placed, placed - (turned @ joints[..., None])[..., 0]
