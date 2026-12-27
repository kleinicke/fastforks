"""Triangle meshes: `marching_cubes` of a sampled field, `Mesh` with Taubin smoothing and PLY / OBJ / STL / GLB writers.

The cube table is built here (not copied): for each of the 256 corner sign patterns, every cube face gets the
segments that cut its corners above the level off (an ambiguous face, two diagonal corners above, cuts each of them
off separately), the segments join into closed loops through the cube, and each loop becomes a triangle fan. Two
cubes that share a face build the same segments on it, so the surface is closed wherever the field is sampled; the
ambiguity rule differs from scikit-image's asymptotic decider only on saddle faces.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core import arrays
from fastforks._core.errors import InputError
from fastforks._core.io import atomic_write, check_suffix
from fastforks._core.lazy import lazy
from fastforks._core.outputs import NumpyOutputs
from fastforks.shared.unique_indices import unique_edges

if TYPE_CHECKING:
    import os
    from collections.abc import Sequence
    from pathlib import Path

    import torch
else:
    torch = lazy("torch")
__all__ = ["MESH_SUFFIXES", "Mesh", "marching_cubes"]

MESH_SUFFIXES = (".ply", ".obj", ".stl", ".glb")
"""Formats of `Mesh.save`: binary PLY and GLB (vertex colours), OBJ (text, vertex colours), binary STL (no colours)."""

_CORNERS = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))
_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))
_FACES = (  # corner cycles and the outward normal of each cube face
    ((0, 3, 2, 1), (0, 0, -1)), ((4, 5, 6, 7), (0, 0, 1)), ((0, 1, 5, 4), (0, -1, 0)),
    ((3, 7, 6, 2), (0, 1, 0)), ((0, 4, 7, 3), (-1, 0, 0)), ((1, 2, 6, 5), (1, 0, 0)),
)  # fmt: skip


@lru_cache(maxsize=1)
def _table() -> torch.Tensor:
    """`case_table` as a tensor."""
    return torch.from_numpy(case_table().copy())


@lru_cache(maxsize=1)
def case_table() -> np.ndarray:
    """`[256, T, 3]` int64 cube-local edge ids of each case's triangles (-1: none), normals toward lower values."""
    cases = []
    for case in range(256):
        nxt = _segments([bool(case >> c & 1) for c in range(8)])
        tris = []
        while nxt:  # follow each closed loop of segments, then fan it
            loop = [next(iter(nxt))]
            while nxt[loop[-1]] != loop[0]:
                loop.append(nxt.pop(loop[-1]))
            nxt.pop(loop[-1])
            tris += _triangulate(loop)
        cases.append(tris)
    out = np.full((256, max(map(len, cases)), 3), -1, np.int64)
    for case, tris in enumerate(cases):
        if tris:
            out[case, : len(tris)] = tris
    out.setflags(write=False)
    return out


def cube_edges() -> tuple[np.ndarray, np.ndarray]:
    """Of the 12 cube edges (`case_table`'s ids): the lower end `[12, 3]` (offsets from the cube origin), its axis."""
    corner = np.array(_CORNERS, np.int64)
    a, b = np.array(_EDGES, np.int64).T
    return np.minimum(corner[a], corner[b]), np.abs(corner[a] - corner[b]).argmax(axis=1)


def _triangulate(loop: list[int]) -> list[tuple[int, int, int]]:
    """Fan of a loop (its orientation kept) from a start whose diagonals all cross the cube's interior.

    A diagonal between two edges of one cube face lies on that face, where the neighbouring cube can build the same
    diagonal: four triangles on one mesh edge. Fanning from the first edge does that on some ambiguous-face cases; a
    start without such diagonals exists for every loop of the 256 cases.
    """
    edge_of = {frozenset(e): i for i, e in enumerate(_EDGES)}
    on_face = [{edge_of[frozenset(e)] for e in zip(c, (*c[1:], c[0]), strict=True)} for c, _ in _FACES]
    for r in range(len(loop)):
        p = loop[r:] + loop[:r]
        if not any({p[0], p[i]} <= s for i in range(2, len(p) - 1) for s in on_face):
            return [(p[0], p[i], p[i + 1]) for i in range(1, len(p) - 1)]
    msg = f"no interior fan for loop {loop}"
    raise AssertionError(msg)


def _segments(above: list[bool]) -> dict[int, int]:
    """Directed segments `edge -> edge` on the cube faces that cut off each run of corners above the level."""
    corner = np.array(_CORNERS, np.float64)
    edge_of = {frozenset(e): i for i, e in enumerate(_EDGES)}
    mid = np.array([(corner[a] + corner[b]) / 2 for a, b in _EDGES])
    nxt = {}
    for cycle, normal in _FACES:
        for k in range(4):  # a run starts at corner k
            if not above[cycle[k]] or above[cycle[k - 1]]:
                continue
            m = k
            while above[cycle[(m + 1) % 4]]:
                m = (m + 1) % 4
            a = edge_of[frozenset((cycle[k - 1], cycle[k]))]
            b = edge_of[frozenset((cycle[m], cycle[(m + 1) % 4]))]
            inside = corner[cycle[k]] - mid[a]  # orient a -> b so the corners above lie on the right
            if np.dot(np.cross(mid[b] - mid[a], inside), normal) > 0:
                a, b = b, a
            nxt[a] = b
    return nxt


@dataclass(frozen=True)
class Mesh(NumpyOutputs):
    """A triangle mesh, on any device, or as NumPy arrays (NumPy outputs).

    Attributes:
        vertices: `[V, 3]` float32 positions (the units of the field's `spacing`).
        faces: `[F, 3]` int64 vertex indices, counter-clockwise seen from the side the normal points to.
        colors: `[V, 3]` uint8 vertex colours, or `None`.
    """

    vertices: torch.Tensor
    faces: torch.Tensor
    colors: torch.Tensor | None = None

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write the mesh; the suffix selects the format (`MESH_SUFFIXES`).

        `.ply`: binary little-endian, float32 xyz, uint8 rgb, int32 faces. `.obj`: text, `v x y z r g b` (colours in
        `[0, 1]`, read by MeshLab and Blender). `.stl`: binary, no colours. `.glb`: binary glTF 2.0 with vertex
        normals and colours (glTF viewers take y as up: rotate an OpenCV-axes mesh, `vertices * [1, -1, -1]`).

        Args:
            path: Output file (written atomically).

        Raises:
            InputError: Unknown suffix, an empty mesh, non-finite vertices, or arrays of the wrong shape.
        """
        suffix = check_suffix(path, MESH_SUFFIXES, type(self).__name__)
        v, f, c = self._arrays()
        write = {".ply": _ply, ".obj": _obj, ".stl": _stl, ".glb": _glb}[suffix]
        atomic_write(path, lambda tmp: write(tmp, v, f, c))

    def smooth(self, iterations: int = 10, strength: float = 0.5) -> Mesh:
        """Taubin smoothing (lambda / mu steps with `mu = -1.02 * lambda`): removes voxel steps without shrinking.

        Args:
            iterations: Lambda / mu step pairs.
            strength: Lambda, the step size of the uniform Laplacian, in `(0, 1)`.

        Returns:
            A new mesh with the same faces and colours.

        Raises:
            InputError: `iterations` below 0 or `strength` outside `(0, 1)`.
        """
        if isinstance(self.vertices, np.ndarray):  # NumPy outputs: smoothed in torch, returned as arrays
            return self._converted("torch").smooth(iterations, strength)._converted("numpy")  # noqa: SLF001
        if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 0:
            msg = f"iterations must be an int >= 0, got {iterations!r}"
            raise InputError(msg)
        if not 0 < strength < 1:
            msg = f"strength must be in (0, 1), got {strength!r}"
            raise InputError(msg)
        v = self.vertices.to(torch.float32).clone()
        edges = _edges(self.faces)
        src, dst = torch.cat([edges[:, 0], edges[:, 1]]), torch.cat([edges[:, 1], edges[:, 0]])
        degree = torch.zeros(len(v), dtype=v.dtype, device=v.device).index_add_(
            0, src, torch.ones_like(src, dtype=v.dtype)
        )
        linked = (degree > 0)[:, None]  # unused vertices stay put
        degree = degree.clamp(min=1)[:, None]
        for _ in range(iterations):
            for step in (strength, -1.02 * strength):
                mean = torch.zeros_like(v).index_add_(0, src, v[dst]) / degree
                v += step * (mean - v) * linked
        return Mesh(v, self.faces, self.colors)

    def remove_islands(self, min_faces: int) -> Mesh:
        """Drop the connected parts (sharing vertices) with fewer than `min_faces` faces, and unused vertices.

        Args:
            min_faces: Smallest part kept.

        Returns:
            A new mesh.
        """
        if isinstance(self.vertices, np.ndarray):
            return self._converted("torch").remove_islands(min_faces)._converted("numpy")  # noqa: SLF001
        if self.faces.numel() == 0:
            return self
        part = _components(_edges(self.faces), len(self.vertices))[self.faces[:, 0]]
        sizes = torch.bincount(part, minlength=len(self.vertices))
        return self._subset(sizes[part] >= min_faces)

    def _subset(self, keep_faces: torch.Tensor) -> Mesh:
        faces = self.faces[keep_faces]
        used = torch.zeros(len(self.vertices), dtype=torch.bool, device=faces.device)
        used[faces.reshape(-1)] = True
        new = torch.cumsum(used, 0) - 1
        colors = None if self.colors is None else self.colors[used]
        return Mesh(self.vertices[used], new[faces], colors)

    def _arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        v = arrays.to_numpy(self.vertices).astype(np.float32, copy=False)
        f = arrays.to_numpy(self.faces)
        c = None if self.colors is None else arrays.to_numpy(self.colors)
        if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3:  # noqa: PLR2004
            msg = f"a mesh has vertices [V, 3] and faces [F, 3], got {v.shape} and {f.shape}"
            raise InputError(msg)
        if c is not None and (c.shape != v.shape or c.dtype != np.uint8):
            msg = f"mesh colors must be uint8 [V, 3] like the vertices {v.shape}, got {c.dtype} {c.shape}"
            raise InputError(msg)
        if not np.isfinite(v).all():
            msg = "mesh vertices must be finite, got NaN / inf positions"
            raise InputError(msg)
        if not len(f):
            msg = "the mesh has no faces (the level is outside the field's range, or everything was removed)"
            raise InputError(msg)
        if f.min() < 0 or f.max() >= len(v):
            msg = f"mesh faces index vertices 0..{len(v) - 1}, got {f.min()}..{f.max()}"
            raise InputError(msg)
        return v, f.astype(np.int32), c


def marching_cubes(  # noqa: PLR0913
    field: torch.Tensor | np.ndarray,
    level: float = 0.0,
    *,
    spacing: Sequence[float] = (1.0, 1.0, 1.0),
    origin: Sequence[float] = (0.0, 0.0, 0.0),
    mask: torch.Tensor | np.ndarray | None = None,
    colors: torch.Tensor | np.ndarray | None = None,
) -> Mesh:
    """The surface where a sampled 3D field crosses `level`, as a closed triangle mesh (plain PyTorch, any device).

    Vertex `i` lies on a grid edge, linearly interpolated, at index coordinates `(a0, a1, a2)` (the field's axes, as
    `skimage.measure.marching_cubes`), so `vertices = origin + index * spacing`. Faces are oriented with their normals
    toward lower values (out of a solid that is above the level inside); vertices on a shared grid edge are shared, so
    the mesh is watertight unless it reaches the grid's border or the `mask`.

    Args:
        field: `[A0, A1, A2]` real samples (e.g. a signed distance, or a 0 / 1 mask with `level=0.5`).
        level: Iso-value; samples above it are inside.
        spacing: Grid step along each axis.
        origin: Position of sample `[0, 0, 0]`.
        mask: Optional `[A0, A1, A2]` bool: only cubes whose eight samples are all in the mask make faces (e.g. the
            observed voxels of a TSDF).
        colors: Optional `[A0, A1, A2, 3]` per-sample colours (uint8, or floats in `[0, 1]`), interpolated along the
            edges like the positions.

    Returns:
        The mesh (empty if the field never crosses the level).

    Raises:
        InputError: A field that is not 3D with at least 2 samples per axis, NaN / inf samples in the mask, or a mask /
            colours / spacing / origin of the wrong shape.
    """
    v = _tensor(field)
    if v.ndim != 3 or min(v.shape) < 2 or v.is_complex() or v.dtype == torch.bool:  # noqa: PLR2004
        msg = (
            f"field must be a real [A0, A1, A2] array with at least 2 samples per axis, got {v.dtype} {tuple(v.shape)}"
        )
        raise InputError(msg)
    v = v.to(torch.float32)
    step, start = _triple(spacing, "spacing"), _triple(origin, "origin")
    if any(s <= 0 for s in step):
        msg = f"spacing must be positive, got {tuple(spacing)}"
        raise InputError(msg)
    m = None if mask is None else _tensor(mask).to(v.device)
    if m is not None and (m.shape != v.shape or m.dtype != torch.bool):
        msg = f"mask must be bool {tuple(v.shape)} like the field, got {m.dtype} {tuple(m.shape)}"
        raise InputError(msg)
    if bool((~torch.isfinite(v) if m is None else ~torch.isfinite(v) & m).any()):
        msg = "the field has NaN / inf samples (in the mask): fill them or pass mask= (the valid samples)"
        raise InputError(msg)
    c = None if colors is None else _tensor(colors).to(v.device)
    if c is not None and c.shape != (*v.shape, 3):
        msg = f"colors must be [A0, A1, A2, 3] like the field {tuple(v.shape)}, got {tuple(c.shape)}"
        raise InputError(msg)
    keys, faces = _crossed_edges(v, level, m)
    _, n1, n2 = v.shape
    flat = keys // 3
    p = torch.stack([flat // (n1 * n2), flat // n2 % n1, flat % n2], dim=1)  # lower end of each crossed edge
    q = p + torch.nn.functional.one_hot(keys % 3, 3)
    f0, f1 = v[p[:, 0], p[:, 1], p[:, 2]], v[q[:, 0], q[:, 1], q[:, 2]]
    t = ((level - f0) / (f1 - f0)).clamp(0, 1)[:, None]
    idx = p.to(torch.float32) + t * (q - p).to(torch.float32)
    verts = idx * torch.tensor(step, device=v.device) + torch.tensor(start, device=v.device)
    rgb = None
    if c is not None:
        c = c.to(torch.float32) / (255.0 if c.dtype == torch.uint8 else 1.0)
        mixed = torch.lerp(c[p[:, 0], p[:, 1], p[:, 2]], c[q[:, 0], q[:, 1], q[:, 2]], t)
        rgb = (mixed.clamp(0, 1) * 255).round().to(torch.uint8)
    return Mesh(verts, faces, rgb)


def _crossed_edges(v: torch.Tensor, level: float, mask: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    """Sorted unique keys `(flat grid index) * 3 + axis` of the edges the faces use, and `[F, 3]` faces into them."""
    above = v > level
    n = tuple(k - 1 for k in v.shape)
    cube = torch.zeros(n, dtype=torch.uint8, device=v.device)  # case of every cube; 1 byte per sample
    for bit, (a, b, c) in enumerate(_CORNERS):
        cube |= above[a : a + n[0], b : b + n[1], c : c + n[2]].to(torch.uint8) << bit
    active = (cube != 0) & (cube != 255)  # noqa: PLR2004
    if mask is not None:
        for a, b, c in _CORNERS:
            active &= mask[a : a + n[0], b : b + n[1], c : c + n[2]]
    pos = torch.nonzero(active)  # [N, 3] cube origins
    tris = _table().to(v.device)[cube[pos[:, 0], pos[:, 1], pos[:, 2]].long()]  # [N, T, 3]
    valid = tris[..., 0] >= 0
    which = tris[valid]  # [F, 3] cube-local edges
    corner = torch.tensor(_CORNERS, device=v.device)
    ends = torch.tensor(_EDGES, device=v.device)
    lo = torch.minimum(corner[ends[:, 0]], corner[ends[:, 1]])  # the lower end of every cube edge, and its axis
    axis = (corner[ends[:, 0]] - corner[ends[:, 1]]).abs().argmax(dim=1)
    at = pos[:, None, None] + lo[tris]  # [N, T, 3, 3]
    at = at[valid]  # [F, 3, 3] grid point of each face corner's edge
    key = ((at[..., 0] * v.shape[1] + at[..., 1]) * v.shape[2] + at[..., 2]) * 3 + axis[which]
    keys, faces = torch.unique(key.reshape(-1), return_inverse=True)
    return keys, faces.reshape(-1, 3)


def _tensor(x: torch.Tensor | np.ndarray) -> torch.Tensor:
    return x if isinstance(x, torch.Tensor) else torch.as_tensor(np.ascontiguousarray(x))


def _triple(values: Sequence[float], name: str) -> tuple[float, float, float]:
    out = tuple(float(x) for x in values)
    if len(out) != 3 or not all(np.isfinite(out)):  # noqa: PLR2004
        msg = f"{name} must be three finite numbers, got {values!r}"
        raise InputError(msg)
    return out


def _edges(faces: torch.Tensor) -> torch.Tensor:
    """`[E, 2]` unique undirected edges of the faces."""
    i, j, k = faces.unbind(1)
    return unique_edges(torch.cat((i, j, k)), torch.cat((j, k, i)))


def _components(edges: torch.Tensor, n: int) -> torch.Tensor:
    """`[n]` component id (the smallest node of the part) of each node of an undirected graph: hooking + jumping."""
    parent = torch.arange(n, device=edges.device)
    u, w = edges[:, 0], edges[:, 1]
    while True:
        pu, pw = parent[u], parent[w]
        differ = pu != pw
        if not bool(differ.any()):
            return parent
        lo, hi = torch.minimum(pu, pw)[differ], torch.maximum(pu, pw)[differ]
        parent.scatter_reduce_(0, hi, lo, "amin")  # hook roots onto smaller roots: no cycles
        while True:
            jumped = parent[parent]
            if torch.equal(jumped, parent):
                break
            parent = jumped


def _normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Area-weighted unit vertex normals; +z where there is none (unused vertices, zero-area faces only)."""
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    length = np.linalg.norm(n, axis=1, keepdims=True)
    out = np.zeros_like(n)
    out[:, 2] = 1  # glTF requires unit normals
    return np.divide(n, length, out=out, where=length > 0)


def _version() -> str:
    from fastforks import __version__  # noqa: PLC0415 - lazy: `fastforks` imports this module

    return f"fastforks {__version__}"


def _ply(path: Path, v: np.ndarray, f: np.ndarray, c: np.ndarray | None) -> None:
    vert = np.empty(len(v), dtype=[("xyz", "<f4", 3)] + ([("rgb", "u1", 3)] if c is not None else []))
    vert["xyz"] = v
    if c is not None:
        vert["rgb"] = c
    face = np.empty(len(f), dtype=[("n", "u1"), ("idx", "<i4", 3)])
    face["n"], face["idx"] = 3, f
    header = ["ply", "format binary_little_endian 1.0", f"comment {_version()}", f"element vertex {len(v)}"]
    header += [f"property float {a}" for a in "xyz"]
    header += [f"property uchar {a}" for a in ("red", "green", "blue")] if c is not None else []
    header += [f"element face {len(f)}", "property list uchar int vertex_indices", "end_header\n"]
    with path.open("wb") as fh:
        fh.write("\n".join(header).encode("ascii"))
        fh.write(vert.tobytes())
        fh.write(face.tobytes())


def _obj(path: Path, v: np.ndarray, f: np.ndarray, c: np.ndarray | None) -> None:
    with path.open("w", encoding="ascii") as fh:
        fh.write(f"# {_version()}\n")
        if c is None:
            np.savetxt(fh, v, fmt="v %.9g %.9g %.9g")  # float32 round trip
        else:
            np.savetxt(fh, np.hstack([v, c / 255.0]), fmt="v %.9g %.9g %.9g %.4g %.4g %.4g")
        np.savetxt(fh, f + 1, fmt="f %d %d %d")


def _stl(path: Path, v: np.ndarray, f: np.ndarray, c: np.ndarray | None) -> None:  # noqa: ARG001 - no colours
    tri = v[f]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(normal, axis=1, keepdims=True)
    data = np.zeros(len(f), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    data["n"] = np.divide(normal, length, out=np.zeros_like(normal), where=length > 0)
    data["v"] = tri
    with path.open("wb") as fh:
        fh.write(_version().encode("ascii").ljust(80, b" ")[:80] + struct.pack("<I", len(f)))
        fh.write(data.tobytes())


def _glb(path: Path, v: np.ndarray, f: np.ndarray, c: np.ndarray | None) -> None:
    parts = [v, _normals(v, f).astype(np.float32)]
    if c is not None:
        # glTF reads vertex colours as linear light; 16 bits, as 8 would show bands in the dark. VEC4: 4-byte aligned
        s = np.arange(256) / 255
        linear = np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)  # noqa: PLR2004 - sRGB (IEC 61966-2-1)
        rgb = np.round(linear * 65535).astype(np.uint16)[c]
        parts.append(np.concatenate([rgb, np.full((len(c), 1), 65535, np.uint16)], axis=1))
    parts.append(f.astype(np.uint32))
    blobs, views, offset = [], [], 0
    for i, a in enumerate(parts):
        b = a.tobytes()
        target = 34963 if i == len(parts) - 1 else 34962  # ELEMENT_ARRAY_BUFFER, ARRAY_BUFFER
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(b), "target": target})
        blobs.append(b)
        offset += len(b)  # every part is a multiple of 4 bytes
    attributes = {"POSITION": 0, "NORMAL": 1} | ({"COLOR_0": 2} if c is not None else {})
    accessors = [
        {"bufferView": 0, "componentType": 5126, "count": len(v), "type": "VEC3",
         "min": v.min(0).tolist(), "max": v.max(0).tolist()},
        {"bufferView": 1, "componentType": 5126, "count": len(v), "type": "VEC3"},
    ]  # fmt: skip
    if c is not None:
        accessors.append({"bufferView": 2, "componentType": 5123, "normalized": True, "count": len(v), "type": "VEC4"})
    accessors.append({"bufferView": len(parts) - 1, "componentType": 5125, "count": f.size, "type": "SCALAR"})
    gltf = {
        "asset": {"version": "2.0", "generator": _version()},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": attributes, "indices": len(parts) - 1, "mode": 4, "material": 0}]}],
        "materials": [{"pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": 1}}],  # the default is metal
        "buffers": [{"byteLength": offset}],
        "bufferViews": views,
        "accessors": accessors,
    }
    text = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    text += b" " * (-len(text) % 4)
    binary = b"".join(blobs)
    total = 12 + 8 + len(text) + 8 + len(binary)
    with path.open("wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, total))  # "glTF", version 2
        fh.write(struct.pack("<II", len(text), 0x4E4F534A) + text)  # JSON
        fh.write(struct.pack("<II", len(binary), 0x004E4942) + binary)  # BIN
