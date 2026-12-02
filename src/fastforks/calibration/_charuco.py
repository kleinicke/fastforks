"""ChArUco boards: a checkerboard with ArUco / AprilTag markers in its white squares (OpenCV's layout).

The markers name the corners, so a board that is partly outside the photo or covered still gives its corners, each
with its id (the same in every camera of a rig).

1. Saddle candidates and a grid grown from the corner directions as for a checkerboard (`_board`), with the edge test
   kept inside the white margin around the markers; grids of any size, the largest first.
2. Every grid cell with its four corners: the marker bits sampled through the cell's homography at full size
   (threshold halfway between the marker's black border and the white margin), matched to the board's markers in
   all 8 orientations of the cell.
3. The grid -> board transform (orientation and offset) that the most markers agree on (at least 2) labels every
   grid corner; corners outside the board are dropped.
4. Sub-pixel refinement as for a checkerboard, with a window inside the white margin.
"""

from __future__ import annotations

import functools
import itertools
import warnings
from dataclasses import dataclass
from importlib import resources
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.errors import InputError
from fastforks._core.lazy import lazy
from fastforks.calibration import _board

if TYPE_CHECKING:
    import torch
    import torch.nn.functional as F
else:
    torch = lazy("torch")
    F = lazy("torch.nn.functional")

_MIN_CORNERS = 8  # a view needs this many corners (on 2 rows and 2 columns) to constrain its pose
_MIN_MARKERS = 2
_GRIDS = 8  # grids decoded per image (the largest first): marker bits form small grids of their own
_MIN_GRID = 6  # nodes of a grid with 2 cells
_DICTS = ("4x4", "5x5", "6x6", "7x7")


@dataclass(frozen=True)
class Charuco:
    """A ChArUco board as OpenCV's `cv2.aruco.CharucoBoard` (non-legacy unless `legacy`).

    Attributes:
        squares: `(columns, rows)` of squares (`(11, 8)` has `10 x 7` inner corners, the corner ids).
        square: Side length of one square (the unit of the poses, e.g. metres).
        marker: Side length of one marker, in the same unit.
        dictionary: `"4x4_50"` ... `"7x7_1000"` (OpenCV's `DICT_NxN_M`), `"aruco_original"`, `"apriltag_16h5"`,
            `"apriltag_25h9"`, `"apriltag_36h10"`, `"apriltag_36h11"` or `"aruco_mip_36h12"`.
        legacy: OpenCV's legacy pattern (`setLegacyPattern(True)`, boards made before OpenCV 4.6): with an even
            row count the top-left square is white.
    """

    squares: tuple[int, int]
    square: float
    marker: float
    dictionary: str = "5x5_100"
    legacy: bool = False

    def __post_init__(self) -> None:
        sx, sy = (int(v) for v in self.squares)
        if sx < 3 or sy < 3:  # noqa: PLR2004 - 2 x 2 inner corners at least
            msg = f"squares must be (columns, rows) of squares, both >= 3, got {self.squares!r}"
            raise InputError(msg)
        if not (0 < self.marker < self.square):
            msg = f"marker must be between 0 and the square side {self.square}, got {self.marker!r}"
            raise InputError(msg)
        codes = _codes(self.dictionary)
        if len(codes) < len(self.cells):
            msg = f"dictionary {self.dictionary!r} has {len(codes)} markers, the board needs {len(self.cells)}"
            raise InputError(msg)

    @property
    def corners(self) -> tuple[int, int]:
        """`(columns, rows)` of inner corners."""
        return self.squares[0] - 1, self.squares[1] - 1

    @property
    def cells(self) -> list[tuple[int, int]]:
        """The `(x, y)` squares holding markers 0, 1, ... (the white ones, row-major)."""
        sx, sy = self.squares
        white = 0 if self.legacy and sy % 2 == 0 else 1
        return [(x, y) for y in range(sy) for x in range(sx) if (x + y) % 2 == white]

    def object_points(self) -> np.ndarray:
        """`[ids, 3]` inner corners on the board (`z = 0`), from its top-left outer corner, as OpenCV."""
        cols, rows = self.corners
        v, u = np.mgrid[:rows, :cols]
        return np.stack(((u.ravel() + 1) * self.square, (v.ravel() + 1) * self.square, np.zeros(cols * rows)), -1)

    def image(self, pixels_per_square: int = 100) -> np.ndarray:
        """The board to print, `[rows * p, columns * p]` uint8.

        As `cv2.aruco.CharucoBoard.generateImage` without a margin; print it at `square` per `p` pixels.
        """
        p = int(pixels_per_square)
        sx, sy = self.squares
        yy, xx = np.mgrid[: sy * p, : sx * p]
        white = sum(self.cells[0]) % 2
        img = np.where((xx // p + yy // p) % 2 == white, 255, 0).astype(np.uint8)
        bits = _codes(self.dictionary)
        side = bits.shape[1]
        # OpenCV's placement: the markers fill the board less a margin of round(gap) pixels, each one at a
        # rounded position and size, its bits scaled by nearest neighbour
        gap = (self.square - self.marker) / 2
        pad = round(gap * p / self.square)
        for k, (x, y) in enumerate(self.cells):
            lo, size = [], 0
            for i, n in ((x, sx), (y, sy)):
                zone = n * p - 2 * pad
                ext = n * self.square - 2 * gap
                lo.append(pad + round(i * self.square / ext * zone))
                size = round(self.marker / ext * zone)
            full = np.zeros((side + 2, side + 2), dtype=np.uint8)
            full[1:-1, 1:-1] = bits[k] * 255
            idx = np.arange(size) * (side + 2) // size
            img[lo[1] : lo[1] + size, lo[0] : lo[0] + size] = full[np.ix_(idx, idx)]
        return img


@functools.cache
def _dictionaries() -> dict[str, np.ndarray]:
    path = resources.files("fastforks.calibration") / "aruco_dictionaries.npz"
    with resources.as_file(path) as p, np.load(p) as z:
        out = {}
        for key in z.files:
            if not key.endswith("_side"):
                side = int(z[key + "_side"])
                out[key] = np.unpackbits(z[key], axis=1, count=side * side).reshape(-1, side, side)
        return out


def _codes(name: str) -> np.ndarray:
    """The marker bits `[n, side, side]` (1 = white) of a dictionary name."""
    key = str(name).lower().removeprefix("dict_")
    table = _dictionaries()
    base, _, count = key.rpartition("_")
    if base in _DICTS and count in ("50", "100", "250", "1000"):
        return table[f"{base}_1000"][: int(count)]
    if key in table and not key.endswith("_1000"):
        return table[key]
    names = [f"{d}_{n}" for d in _DICTS for n in (50, 100, 250, 1000)] + [k for k in table if not k.endswith("_1000")]
    msg = f"dictionary must be one of {', '.join(names)}, got {name!r}"
    raise InputError(msg)


_DIHEDRAL = [  # the 8 signed permutation matrices: grid axes -> board axes (turns and mirrors)
    np.array(m) for sx, sy in itertools.product((1, -1), repeat=2) for m in ([[sx, 0], [0, sy]], [[0, sx], [sy, 0]])
]
_TURNS = [a for a in range(8) if round(np.linalg.det(_DIHEDRAL[a])) == 1]
_MIRRORS = [a for a in range(8) if round(np.linalg.det(_DIHEDRAL[a])) == -1]


@functools.cache
def _layout(spec: Charuco) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Cell-local sample points (bits, black border, white margin), the bit order per orientation, the tolerance.

    Bits are sampled in the grid cell's own `(s, t)` frame; `perm[a]` reorders them into the board frame under
    orientation `_DIHEDRAL[a]`. The tolerance is the bit errors corrected: half the smallest distance between two
    of the board's markers in any turn (or a marker and its own turns), minus one; mirror images cannot be seen.
    """
    side = _codes(spec.dictionary).shape[1]
    o = (1 - spec.marker / spec.square) / 2
    cell = (spec.marker / spec.square) / (side + 2)
    c = o + (np.arange(side + 2) + 0.5) * cell  # bit-lattice centres, border included
    t, s = np.meshgrid(c, c, indexing="ij")
    lattice = np.stack((s, t), -1)  # [side + 2, side + 2, 2] (s, t)
    bits = lattice[1:-1, 1:-1].reshape(-1, 2)
    ring = np.ones((side + 2, side + 2), dtype=bool)
    ring[1:-1, 1:-1] = False
    border = lattice[ring]
    f = np.linspace(0.25, 0.75, 5)
    h = o / 2
    margin = np.concatenate([np.stack((f, np.full(5, v)), -1) for v in (h, 1 - h)]
                            + [np.stack((np.full(5, v), f), -1) for v in (h, 1 - h)])  # fmt: skip
    centred = np.stack(np.meshgrid(np.arange(side), np.arange(side), indexing="xy"), -1).reshape(-1, 2) - (side - 1) / 2
    perm = []
    for a in _DIHEDRAL:  # board bit (x, y) centred = a @ grid bit centred
        g = centred @ np.linalg.inv(a).T + (side - 1) / 2
        perm.append(np.rint(g[:, 1]).astype(int) * side + np.rint(g[:, 0]).astype(int))
    codes = _codes(spec.dictionary)[: len(spec.cells)].reshape(len(spec.cells), -1)
    turned = np.stack([codes[:, perm[a]] for a in _TURNS])  # [4, m, bits]
    dist = (turned[:, :, None] != codes[None, None]).sum(-1)  # [4, m, m]
    dist[0][np.diag_indices(len(codes))] = side * side  # _TURNS[0]: the identity
    tol = max(0, (int(dist.min()) - 1) // 2)
    return bits, border, margin, np.stack(perm), tol


def _quads(xy: np.ndarray, local: np.ndarray) -> np.ndarray:
    """Points `[C, P, 2]` of the cells `xy [C, 4, 2]` (corners at s, t = 00, 10, 11, 01) at `local [P, 2]` (s, t).

    The projective map of the unit square onto each quad (Heckbert's closed form).
    """
    x0, x1, x2, x3 = (xy[:, k, 0, None] for k in range(4))
    y0, y1, y2, y3 = (xy[:, k, 1, None] for k in range(4))
    dx1, dx2, dx3 = x1 - x2, x3 - x2, x0 - x1 + x2 - x3
    dy1, dy2, dy3 = y1 - y2, y3 - y2, y0 - y1 + y2 - y3
    den = dx1 * dy2 - dx2 * dy1
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)  # noqa: PLR2004 - a degenerate cell decodes as garbage
    g, h = (dx3 * dy2 - dx2 * dy3) / den, (dx1 * dy3 - dx3 * dy1) / den
    a, b, d, e = x1 - x0 + g * x1, x3 - x0 + h * x3, y1 - y0 + g * y1, y3 - y0 + h * y3
    s, t = local[None, :, 0], local[None, :, 1]
    w = g * s + h * t + 1
    return np.stack(((a * s + b * t + x0) / w, (d * s + e * t + y0) / w), -1)


def _decode(
    spec: Charuco, img: torch.Tensor, nodes: dict[tuple[int, int], np.ndarray]
) -> tuple[np.ndarray, np.ndarray, int] | None:
    """The grid -> board transform `(a, offset)` (board node = a @ grid node + offset) and the markers agreeing.

    None unless 2 markers agree, or 1 matches without a bit error (a grid cut off from the rest of the board).
    """
    keys = [k for k in nodes if all((k[0] + du, k[1] + dv) in nodes for du, dv in ((1, 0), (1, 1), (0, 1)))]
    if not keys:
        return None
    quad = np.stack([[nodes[(u + du, v + dv)] for du, dv in ((0, 0), (1, 0), (1, 1), (0, 1))] for u, v in keys])
    bits, border, margin, perm, tol = _layout(spec)
    local = np.concatenate((bits, border, margin))
    pts = torch.from_numpy(_quads(quad, local)).to(img.device)
    vals = _board._sample(img, pts[None])[0].cpu().numpy()  # noqa: SLF001 - one package
    nb, nr = len(bits), len(border)
    vb, vr, vm = vals[:, :nb], vals[:, nb : nb + nr], vals[:, nb + nr :]
    black, white = np.median(vr, 1), np.median(vm, 1)
    contrast = white - black
    thr = 0.5 * (black + white)[:, None]
    ok = (contrast > 0.08) & ((vr < thr).mean(1) >= 0.9)  # noqa: PLR2004 - a marker: dark ring in a white margin
    ok &= contrast > 0.3 * np.median(contrast[ok]) if ok.any() else ok
    if not ok.any():
        return None
    word = (vb > thr)[ok]  # [k, bits] in the grid cell's frame
    cells_ok = np.array(keys)[ok]
    # the board is seen from the front: grid -> board keeps the grid's handedness in the image
    e1, e2 = quad[ok, 1] - quad[ok, 0], quad[ok, 3] - quad[ok, 0]
    hand = np.median(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    codes = _codes(spec.dictionary)[: len(spec.cells)].reshape(len(spec.cells), -1).astype(bool)
    board_cells = np.array(spec.cells, dtype=np.float64)
    votes: dict[tuple[int, int, int], list[int]] = {}
    for a in _TURNS if hand > 0 else _MIRRORS:
        dist = (word[:, None, perm[a]] != codes[None]).sum(-1)  # [k, m]
        best = dist.argmin(1)
        err = dist[np.arange(len(best)), best]
        hit = err <= tol
        # cell centre (u + 0.5, v + 0.5) -> square centre: offset = square + 0.5 - a (cell + 0.5), in half squares
        off = 2 * (board_cells[best[hit]] + 0.5) - (2 * (cells_ok[hit] + 0.5)) @ _DIHEDRAL[a].T
        for (ox, oy), e in zip(np.rint(off).astype(int), err[hit], strict=True):
            v = votes.setdefault((a, int(ox), int(oy)), [0, 0])
            v[0] += 1
            v[1] += int(e)
    if not votes:
        return None
    (a, ox, oy), (count, errors) = max(votes.items(), key=lambda kv: (kv[1][0], -kv[1][1]))
    if count < _MIN_MARKERS and errors > 0:
        return None
    return _DIHEDRAL[a], np.array([ox, oy]) / 2, count


def _label(spec: Charuco, nodes: dict[tuple[int, int], np.ndarray], a: np.ndarray, off: np.ndarray) -> np.ndarray:
    """Corners `[ids, 2]` (NaN where not seen) from the grid nodes and the grid -> board transform."""
    cols, rows = spec.corners
    out = np.full((cols * rows, 2), np.nan)
    for (u, v), p in nodes.items():
        bx, by = np.rint(a @ np.array([u, v]) + off).astype(int) - 1  # board node (x, y) is inner corner (x-1, y-1)
        if 0 <= bx < cols and 0 <= by < rows:
            out[by * cols + bx] = p
    return out


def _enough(spec: Charuco, corners: np.ndarray) -> bool:
    seen = np.flatnonzero(np.isfinite(corners[:, 0]))
    cols = spec.corners[0]
    return len(seen) >= _MIN_CORNERS and len(set(seen % cols)) >= 2 and len(set(seen // cols)) >= 2  # noqa: PLR2004


def find(gray: torch.Tensor, spec: Charuco) -> list[np.ndarray | None]:
    """Corners `[ids, 2]` (pixels, float64; NaN rows where not seen) of each image of `gray [B, 1, H, W]`, or None."""
    h, w = gray.shape[-2:]
    cols, rows = spec.corners
    side = _codes(spec.dictionary).shape[1]
    margin = (1 - spec.marker / spec.square) / 2
    keep = 4 * cols * rows + (side + 1) ** 2 * len(spec.cells) + 256  # the marker bits add saddles of their own
    out: list[np.ndarray | None] = [None] * gray.shape[0]
    found: list[tuple[int, np.ndarray]] = []
    scale0 = min(1.0, _board._DETECT_SIDE / max(h, w))  # noqa: SLF001 - one package
    for b in range(gray.shape[0]):
        img = gray[b : b + 1]
        # then at twice the size (small squares: the corner test must stay inside the white margin), then half
        for scale in dict.fromkeys((scale0, min(1.0, 2 * scale0), scale0 / 2)):
            if min(h, w) * scale < 64:  # noqa: PLR2004 - too small to search
                break
            small = img if scale == 1 else F.interpolate(img, scale_factor=scale, mode="bilinear", antialias=True)
            corners = _find_one(spec, img, small, scale, keep, min(0.2, 0.45 * margin))
            if corners is not None:
                found.append((b, corners))
                break
    for b, corners in found:  # refine: a window inside the white margin around the markers, per corner
        seen = np.isfinite(corners[:, 0])
        # the window's corners (sqrt 2 half out) stay off the markers, under perspective too (the cell height)
        height = _lattice(corners.reshape(rows, cols, 2))[2].ravel()[seen]
        half = np.clip(np.floor(min(0.3, 0.75 * margin) * height), 2, 25).astype(np.int64)
        refined = corners.copy()
        refined[seen] = _board.refine_corners(gray[b : b + 1], corners[seen][None], half[None])[0]
        refined[_off_grid(refined.reshape(rows, cols, 2)).ravel()] = np.nan
        out[b] = refined if _enough(spec, refined) else None
    return out


def _at(a: np.ndarray, dv: int, du: int) -> np.ndarray:
    """`a [rows, cols, ...]` shifted: entry `[v, u]` is `a[v + dv, u + du]`, NaN outside."""
    rows, cols = a.shape[:2]
    out = np.full_like(a, np.nan)
    v0, v1, u0, u1 = max(0, -dv), min(rows, rows - dv), max(0, -du), min(cols, cols - du)
    if v0 < v1 and u0 < u1:
        out[v0:v1, u0:u1] = a[v0 + dv : v1 + dv, u0 + du : u1 + du]
    return out


def _nanmedian(stack: list[np.ndarray]) -> np.ndarray:
    with warnings.catch_warnings():  # all-NaN entries stay NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(np.stack(stack), axis=0)


def _lattice(grid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The local grid of `grid [rows, cols, 2]` (NaN: not seen) at each corner.

    `(U, V, height)`: the column and row steps `[rows, cols, 2]`, the medians of the steps in the corner's 5 x 5
    neighbourhood that do not touch the corner itself (a wrong corner cannot vouch for itself), and the cell height
    `[rows, cols]` (area / longest side: the distance between grid lines under perspective; the median where unknown).
    """
    du = np.concatenate((grid[:, 1:] - grid[:, :-1], np.full_like(grid[:, :1], np.nan)), 1)  # (v, u) -> (v, u + 1)
    dv = np.concatenate((grid[1:] - grid[:-1], np.full_like(grid[:1], np.nan)), 0)  # (v, u) -> (v + 1, u)
    near = range(-2, 3)
    u = _nanmedian([_at(du, a, b) for a in near for b in range(-2, 2) if not (a == 0 and b in {-1, 0})])
    v = _nanmedian([_at(dv, a, b) for a in range(-2, 2) for b in near if not (b == 0 and a in {-1, 0})])
    area = np.abs(u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0])
    height = area / np.maximum(np.linalg.norm(u, axis=-1), np.linalg.norm(v, axis=-1))
    known = np.isfinite(height) & (height > 0)
    fallback = float(np.median(height[known])) if known.any() else 10.0
    return u, v, np.where(known, height, fallback)


def _off_grid(grid: np.ndarray, tol: float = 0.25) -> np.ndarray:
    """`[rows, cols]` corners further than `tol` cell heights from where their grid neighbours put them.

    The prediction is the median of the midpoints of opposite neighbours, the linear extrapolations of two in a row
    (rows, columns, diagonals) and each neighbour plus the local step. Catches a saddle in a marker, or one a row
    off, taken for a corner.
    """
    u, v, height = _lattice(grid)
    preds = [_at(grid, 0, -1) + u, _at(grid, 0, 1) - u, _at(grid, -1, 0) + v, _at(grid, 1, 0) - v]
    for dv, du in ((0, 1), (1, 0), (1, 1), (1, -1)):
        preds.append((_at(grid, -dv, -du) + _at(grid, dv, du)) / 2)
        preds.append(2 * _at(grid, dv, du) - _at(grid, 2 * dv, 2 * du))
        preds.append(2 * _at(grid, -dv, -du) - _at(grid, -2 * dv, -2 * du))
    err = np.linalg.norm(grid - _nanmedian(preds), axis=-1)
    return np.isfinite(err) & (err > tol * height)


def _find_one(  # noqa: PLR0913, PLR0917 - one image at one detection size
    spec: Charuco, img: torch.Tensor, small: torch.Tensor, scale: float, keep: int, side: float
) -> np.ndarray | None:
    c = _board.candidates(small, keep, side)[0]
    if len(c.xy) < _MIN_CORNERS:
        return None
    nb = _board._links(c)  # noqa: SLF001 - one package
    order = np.argsort(-c.score * ((nb >= 0).sum(1) == 4))  # noqa: PLR2004
    grids: list[dict[int, tuple[int, int]]] = []
    tried: set[int] = set()
    for seed in order[: 2 * _board._SEEDS]:  # noqa: SLF001 - one package; saddles in the markers seed grids too
        if int(seed) in tried:
            continue
        coords = _board._grow(int(seed), c.xy, c.dirs, nb)  # noqa: SLF001
        if coords is None:
            tried.add(int(seed))
            continue
        tried.update(coords)
        if len(coords) >= _MIN_GRID:
            grids.append(coords)
    # every grid that decodes adds its corners: a covered board or strong distortion splits the board into grids
    out = np.full((len(spec.object_points()), 2), np.nan)
    clash = np.zeros(len(out), dtype=bool)
    markers = 0
    for coords in sorted(grids, key=len, reverse=True)[:_GRIDS]:
        nodes = {uv: (c.xy[i] + 0.5) / scale - 0.5 for i, uv in coords.items()}
        dec = _decode(spec, img, nodes)
        if dec is None:
            continue
        corners = _label(spec, nodes, dec[0], dec[1])
        markers += dec[2]
        new = np.isfinite(corners[:, 0])
        both = new & np.isfinite(out[:, 0])
        clash[both] |= np.linalg.norm(corners[both] - out[both], axis=1) > 1.5 / scale
        out[new & ~both] = corners[new & ~both]
    out[clash] = np.nan
    return out if markers >= _MIN_MARKERS and _enough(spec, out) else None
