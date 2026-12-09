"""A COLMAP sparse model in plain Python: cameras, images with their 2D observations, 3D points (binary or text).

No pycolmap needed. Pixel coordinates follow fastforks (and OpenCV): the centre of the first pixel is `(0, 0)`, so
COLMAP's `x, y` and `cx, cy` (pixel centres at `+0.5`) are read as `x - 0.5, y - 0.5`.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from fastforks._core.errors import InputError
from fastforks._core.outputs import short_repr

if TYPE_CHECKING:
    from fastforks.stereo.geometry.cameras import Camera

__all__ = ["ColmapImage", "ColmapModel", "read_colmap_model"]

_OBSERVATION = np.dtype([("x", "<f8"), ("y", "<f8"), ("id", "<i8")])
_POINT = struct.Struct("<Q3d3BdQ")  # id, xyz, rgb, error, track length


@dataclass(frozen=True)
class ColmapImage:
    """One registered image of a COLMAP model.

    Attributes:
        name: The image file name, relative to the image folder of the reconstruction.
        camera_id: Key of its camera in `ColmapModel.cameras`.
        world_to_cam: `[4, 4]` float64 (`x_cam = R X + t`, OpenCV axes).
        points2d: `[N, 2]` float64 keypoints in pixels of the camera's size (fastforks pixel centres).
        point3d_ids: `[N]` int64 id of the 3D point each keypoint observes, -1 for none.
    """

    name: str
    camera_id: int
    world_to_cam: np.ndarray
    points2d: np.ndarray
    point3d_ids: np.ndarray

    __repr__ = short_repr


@dataclass(frozen=True)
class ColmapModel:
    """A COLMAP sparse model (`cameras`, `images`, `points3D`).

    Attributes:
        path: The folder the model was read from.
        cameras: Camera id -> `Camera` (`stereo.geometry` models: pinhole, pinhole-opencv, kb4, ...).
        images: Image id -> `ColmapImage`.
        point_ids: `[P]` int64 ids of the 3D points, sorted.
        points: `[P, 3]` float64 world coordinates.
        colors: `[P, 3]` uint8 RGB.
        errors: `[P]` float64 mean reprojection error in pixels.
    """

    path: Path
    cameras: dict[int, Camera]
    images: dict[int, ColmapImage]
    point_ids: np.ndarray
    points: np.ndarray
    colors: np.ndarray
    errors: np.ndarray

    __repr__ = short_repr

    def xyz(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World points of the 3D point `ids` (`[N]` int64, -1 allowed): `([N, 3] float64, [N] bool found)`."""
        ids = np.asarray(ids, dtype=np.int64)
        if not len(self.point_ids):
            return np.full((*ids.shape, 3), np.nan), np.zeros(ids.shape, bool)
        pos = np.clip(np.searchsorted(self.point_ids, ids), 0, len(self.point_ids) - 1)
        found = self.point_ids[pos] == ids
        return np.where(found[..., None], self.points[pos], np.nan), found


def model_folder(path: str | Path) -> Path:
    """The folder holding `cameras.bin` / `.txt`: `path` itself, or the `sparse/0` / `sparse` / `0` under it."""
    p = Path(path)
    for c in (p, p / "sparse" / "0", p / "sparse", p / "0"):
        if (c / "cameras.bin").is_file() or (c / "cameras.txt").is_file():
            return c
    if p.is_file() and p.name in ("cameras.bin", "cameras.txt", "images.bin", "images.txt"):
        return p.parent
    msg = (
        f"{p}: no COLMAP model (cameras.bin / cameras.txt) in it or in sparse/0 under it; pass the model folder, e.g."
        " the model_path matching.sfm.reconstruct reports"
    )
    raise InputError(msg)


def read_colmap_model(path: str | Path) -> ColmapModel:
    """Read a COLMAP sparse model: binary (`.bin`) or text (`.txt`) `cameras`, `images` and `points3D`.

    ```python
    model = matching.read_colmap_model("scene/sparse/0")  # or the scene folder holding sparse/0
    image = next(iter(model.images.values()))
    xyz, found = model.xyz(image.point3d_ids)  # the 3D point of every keypoint (NaN where none)
    ```

    Args:
        path: The model folder (or a folder with `sparse/0`, or one of its files).

    Returns:
        The `ColmapModel`. The tracks of the 3D points are not kept: `ColmapImage.point3d_ids` hold the same links.

    Raises:
        InputError: No model there, a file missing or malformed, an unsupported camera model.
    """
    from fastforks.stereo.geometry.calib_formats import _colmap_cameras  # noqa: PLC0415 - imports the stereo task

    folder = model_folder(path)
    ext = ".bin" if (folder / "cameras.bin").is_file() else ".txt"
    cameras = _colmap_cameras(folder, ext)
    images = _read_images(folder / f"images{ext}")
    ids, xyz, rgb, err = _read_points(folder / f"points3D{ext}")
    order = np.argsort(ids, kind="stable")
    for image in images.values():
        if image.camera_id not in cameras:
            msg = f"{folder}: image {image.name} uses camera {image.camera_id}, which cameras{ext} does not have"
            raise InputError(msg)
    return ColmapModel(folder, cameras, images, ids[order], xyz[order], rgb[order], err[order])


def _read(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as e:
        msg = f"{path}: cannot read: {e.strerror or e}"
        raise InputError(msg) from None


def _image(name: str, q: tuple[float, ...], t: tuple[float, ...], cid: int, obs: np.ndarray) -> ColmapImage:
    from fastforks.stereo.geometry.calib_formats import _quat_to_rot  # noqa: PLC0415 - imports the stereo task

    x = np.eye(4)
    x[:3, :3] = _quat_to_rot(q)  # ty: ignore[invalid-argument-type]
    x[:3, 3] = t
    points = np.stack([obs["x"] - 0.5, obs["y"] - 0.5], -1) if len(obs) else np.zeros((0, 2))
    return ColmapImage(name, int(cid), x, points.astype(np.float64), obs["id"].astype(np.int64))


def _read_images(path: Path) -> dict[int, ColmapImage]:
    raw = _read(path)
    out: dict[int, ColmapImage] = {}
    if path.suffix == ".bin":
        try:
            (count,), pos = struct.unpack_from("<Q", raw), 8
            for _ in range(count):
                iid, *rest = struct.unpack_from("<i4d3di", raw, pos)
                pos += 64
                end = raw.index(b"\0", pos)
                name = raw[pos:end].decode()
                (n,) = struct.unpack_from("<Q", raw, end + 1)
                pos = end + 9
                obs = np.frombuffer(raw, _OBSERVATION, n, pos)
                pos += 24 * n
                out[iid] = _image(name, tuple(rest[:4]), tuple(rest[4:7]), rest[7], obs)
        except (struct.error, ValueError):
            msg = f"{path}: truncated or malformed images.bin"
            raise InputError(msg) from None
        return out
    lines = [ln for ln in raw.decode().splitlines() if not ln.lstrip().startswith("#")]
    i = 0
    while i < len(lines):
        t = lines[i].split()
        i += 1
        if not t:
            continue
        try:
            iid, q, tr, cid, name = int(t[0]), tuple(map(float, t[1:5])), tuple(map(float, t[5:8])), int(t[8]), t[9]
        except (ValueError, IndexError):
            msg = f"{path}: not an image line (IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME): {lines[i - 1][:60]!r}"
            raise InputError(msg) from None
        values = lines[i].split() if i < len(lines) else []
        i += 1
        try:
            flat = np.array(values, dtype=np.float64).reshape(-1, 3)
        except ValueError:
            msg = f"{path}: the line after image {name} must be its points (X Y POINT3D_ID triples), got {values[:6]}"
            raise InputError(msg) from None
        obs = np.zeros(len(flat), _OBSERVATION)
        obs["x"], obs["y"], obs["id"] = flat[:, 0], flat[:, 1], flat[:, 2].astype(np.int64)
        out[iid] = _image(" ".join(t[9:]) if len(t) > 10 else name, q, tr, cid, obs)  # noqa: PLR2004 - names with spaces
    return out


def _read_points(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    raw = _read(path)
    ids: list[int] = []
    xyz: list[tuple[float, float, float]] = []
    rgb: list[tuple[int, int, int]] = []
    err: list[float] = []
    if path.suffix == ".bin":
        try:
            (count,), pos = struct.unpack_from("<Q", raw), 8
            for _ in range(count):
                pid, x, y, z, r, g, b, e, n = _POINT.unpack_from(raw, pos)
                pos += _POINT.size + 8 * n  # the track: (image id, point2D index) int32 pairs
                ids.append(pid)
                xyz.append((x, y, z))
                rgb.append((r, g, b))
                err.append(e)
        except struct.error:
            msg = f"{path}: truncated or malformed points3D.bin"
            raise InputError(msg) from None
    else:
        for line in raw.decode().splitlines():
            t = line.split()
            if not t or t[0].startswith("#"):
                continue
            try:
                ids.append(int(t[0]))
                xyz.append((float(t[1]), float(t[2]), float(t[3])))
                rgb.append((int(t[4]), int(t[5]), int(t[6])))
                err.append(float(t[7]))
            except (ValueError, IndexError):
                msg = f"{path}: not a point line (POINT3D_ID X Y Z R G B ERROR TRACK[]): {line[:60]!r}"
                raise InputError(msg) from None
    return (
        np.array(ids, dtype=np.int64),
        np.array(xyz, dtype=np.float64).reshape(-1, 3),
        np.array(rgb, dtype=np.uint8).reshape(-1, 3),
        np.array(err, dtype=np.float64),
    )
