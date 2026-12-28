"""Camera and rig calibration from checkerboard or ChArUco photos.

Corners on the GPU, Zhang + Levenberg-Marquardt in float64.

```python
from fastforks import calibration

cal = calibration.calibrate_board("board_photos/", board=(9, 6), square=0.025)  # inner corners, metres
cal.camera, cal.rms            # a stereo.geometry camera (pinhole-opencv), RMS reprojection error in pixels
cal.save("camera.yaml")        # OpenCV FileStorage; "ros" / "kalibr" too

rig = calibration.calibrate_rig(["left/", "right/"], board=(9, 6), square=0.025)
stereo = rig.stereo()          # stereo.geometry.StereoRig -> geometry.rectify(stereo)
rig.save("stereo.yaml")        # K1 D1 K2 D2 R T, read back by stereo.geometry.read_calib

board = calibration.Charuco((11, 8), square=0.03, marker=0.022, dictionary="5x5_100")  # as cv2.aruco.CharucoBoard
cal = calibration.calibrate_board("charuco_photos/", board)  # partly visible boards count too
```
"""

from __future__ import annotations

import os
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeAlias

import numpy as np

from fastforks._core.errors import InputError
from fastforks._core.image import ImageLike, to_rgb_batches
from fastforks._core.lazy import lazy
from fastforks._core.model import resolve_device
from fastforks._core.small_linalg import linalg
from fastforks.calibration import _board, _charuco
from fastforks.calibration import _solve as sv
from fastforks.calibration._charuco import Charuco
from fastforks.stereo.geometry.calib_write import WriteFormat, write_calib
from fastforks.stereo.geometry.cameras import KB4, Camera, Pinhole, PinholeOpenCV, camera
from fastforks.stereo.geometry.rig import StereoRig

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch
else:
    torch = lazy("torch")

BoardModel = Literal["pinhole", "radtan", "opencv", "kb4"]
Images: TypeAlias = "Sequence[ImageLike] | np.ndarray | torch.Tensor | str | os.PathLike[str]"
Board = tuple[int, int] | Charuco
_MIN_VIEWS = 3
_OUTLIER = 4.0  # a view whose RMS is above this many times the median (and above 1 px) is left out


@dataclass
class BoardCalibration:
    """A camera calibrated from board views.

    Attributes:
        camera: The camera (`stereo.geometry` model: `pinhole`, `pinhole-opencv` or `kb4`).
        model: The calibration model (`"pinhole"`, `"radtan"`, `"opencv"` or `"kb4"`).
        rms: RMS reprojection error over the used views, pixels.
        view_rms: `[V]` RMS per used view.
        used: `[n_images]` bool: the board was found and the view kept.
        corners: Per input image the corners `[cols * rows, 2]` (pixels; row-major, OpenCV order; ChArUco: NaN rows
            for corners not seen) or None.
        rotations: `[V, 3, 3]` board-to-camera rotations of the used views.
        translations: `[V, 3]` board-to-camera translations, in the unit of `square`.
        std: One standard deviation of each intrinsic (`fx fy cx cy` and the coefficients) from the covariance.
        seconds: Time per stage (`load`, `detect`, `solve`).
    """

    camera: Camera
    model: str
    rms: float
    view_rms: np.ndarray
    used: np.ndarray
    corners: list[np.ndarray | None]
    rotations: np.ndarray
    translations: np.ndarray
    std: dict[str, float]
    seconds: dict[str, float] = field(default_factory=dict)

    @property
    def K(self) -> np.ndarray:  # noqa: N802 - the usual name
        """`[3, 3]` camera matrix."""
        c = self.camera
        return np.array([[c.fx, 0, c.cx], [0, c.fy, c.cy], [0, 0, 1]])

    @property
    def distortion(self) -> np.ndarray:
        """Distortion coefficients in OpenCV order (`k1 k2 p1 p2 [k3]` or `cv2.fisheye` `k1..k4`)."""
        n = {"pinhole": 0, "radtan": 4, "opencv": 5, "kb4": 4}[self.model]
        cam = self.camera
        assert isinstance(cam, (Pinhole, PinholeOpenCV, KB4))  # noqa: S101 - the calibrated models
        return np.array(cam.coefficients[:n], dtype=np.float64)

    def save(self, path: str | os.PathLike[str], format: WriteFormat = "opencv") -> Path:  # noqa: A002
        """Write the camera (`"opencv"`, `"ros"` or `"kalibr"`); see `stereo.geometry.write_calib`."""
        return write_calib(path, self.camera, format)


@dataclass
class RigCalibration:
    """Cameras calibrated together; camera 0 is the reference.

    Attributes:
        cameras: One camera per input folder / list.
        rotations: `[C, 3, 3]` rotation camera-0 -> camera `c` (`X_c = R X_0 + t`; the identity for camera 0).
        translations: `[C, 3]` in the unit of `square`.
        rms: RMS reprojection error over all used observations, pixels.
        camera_rms: `[C]` RMS per camera.
        used: `[V, C]` bool: view `v` of camera `c` was used.
        corners: Per camera, per view the corners or None.
        seconds: Time per stage.
    """

    cameras: list[Camera]
    rotations: np.ndarray
    translations: np.ndarray
    rms: float
    camera_rms: np.ndarray
    used: np.ndarray
    corners: list[list[np.ndarray | None]]
    seconds: dict[str, float] = field(default_factory=dict)

    @property
    def poses(self) -> np.ndarray:
        """`[C, 4, 4]` camera-from-camera-0 transforms."""
        t = np.tile(np.eye(4), (len(self.cameras), 1, 1))
        t[:, :3, :3], t[:, :3, 3] = self.rotations, self.translations
        return t

    def stereo(self, left: int = 0, right: int = 1) -> StereoRig:
        """The pair `left`, `right` as a `stereo.geometry.StereoRig` (pass it to `geometry.rectify`)."""
        rel = self.poses[right] @ np.linalg.inv(self.poses[left])
        return StereoRig(self.cameras[left], self.cameras[right], rel[:3, :3], rel[:3, 3])

    def save(self, path: str | os.PathLike[str], format: WriteFormat = "opencv") -> Path:  # noqa: A002
        """Write the rig: `"opencv"` (two cameras, `K1 D1 K2 D2 R T`) or `"kalibr"` (any number)."""
        if format == "kalibr":
            return write_calib(path, self.cameras, "kalibr", poses=self.poses)
        if len(self.cameras) != 2:  # noqa: PLR2004
            msg = f"format {format!r} holds one stereo pair; a rig of {len(self.cameras)} cameras needs 'kalibr'"
            raise InputError(msg)
        return write_calib(path, self.stereo(), format)


def _folder(path: str | os.PathLike[str], what: str) -> list[str]:
    root = Path(path)
    if not root.is_dir():
        msg = f"{what} must be a list of images, a [N, ...] batch or a folder, got the path {path}"
        raise InputError(msg)
    from fastforks.matching.sfm import IMAGE_SUFFIXES  # noqa: PLC0415 - heavy module, only for folders

    images = sorted(str(p) for p in root.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file())
    if not images:
        msg = f"no images ({', '.join(IMAGE_SUFFIXES)}) in {root}"
        raise InputError(msg)
    return images


def _gray(images: Images, device: torch.device, what: str, *, one_ok: bool = False) -> torch.Tensor:
    """`[N, 1, H, W]` float32 luminance in `[0, 1]` (`one_ok`: one image is a batch of one)."""
    if isinstance(images, (str, os.PathLike)):
        images = [str(images)] if one_ok and Path(images).is_file() else _folder(images, what)
    array = isinstance(images, (np.ndarray, torch.Tensor))
    one = array and (images.ndim == 2 or (images.ndim == 3 and (images.shape[-1] in (3, 4) or images.shape[0] == 3)))  # noqa: PLR2004 - [H, W], [H, W, C], [3, H, W]
    if one and not one_ok:
        msg_0 = f"{what}: one image is not enough; pass a list, a [N, ...] batch or a folder"
        raise InputError(msg_0)
    if one:
        images = [images]
    elif not array and (isinstance(images, bytes) or not hasattr(images, "__len__")):
        msg_0 = f"{what} must be a list of images, a [N, ...] batch or a folder"
        raise InputError(msg_0)
    items = list(images)
    gray8 = [i for i in items if isinstance(i, np.ndarray) and i.ndim == 2 and i.dtype == np.uint8]  # noqa: PLR2004 - [H, W]
    if items and len(gray8) == len(items) and len({i.shape for i in gray8}) == 1:  # cv2 IMREAD_GRAYSCALE: no RGB trip
        return torch.cat([torch.from_numpy(i).to(device)[None, None] for i in gray8]).float().div_(255)
    frames = to_rgb_batches(items, device)
    if not frames:
        msg_0 = f"{what}: no images"
        raise InputError(msg_0)
    sizes = {tuple(f.shape[-2:]) for f in frames}
    if len(sizes) > 1:
        msg_0 = f"the {what} must have one size, got {sorted(sizes)}"
        raise InputError(msg_0)
    # per frame (in the cache), as one [N, 3, H, W] batch would be 3 x the memory
    return torch.cat([(0.299 * f[:, :1] + 0.587 * f[:, 1:2] + 0.114 * f[:, 2:]).clamp_(0, 1) for f in frames])


def _board_size(board: Board) -> tuple[int, int]:
    if isinstance(board, Charuco):
        return board.corners
    try:
        cols, rows = (int(v) for v in board)
    except (TypeError, ValueError):
        cols = rows = 0
    if cols < 2 or rows < 2:  # noqa: PLR2004
        msg = f"board must be (columns, rows) of inner corners, both >= 2, or a Charuco, got {board!r}"
        raise InputError(msg)
    return cols, rows


def find_board(images: Images, board: Board, *, device: str | torch.device | None = None) -> list[np.ndarray | None]:
    """Checkerboard or ChArUco corners of each image.

    Args:
        images: One image, paths, arrays / tensors, a `[N, ...]` batch or a folder (one size).
        board: `(columns, rows)` of inner corners, as `cv2.findChessboardCorners`' `patternSize`, or a `Charuco`.
        device: Where the detection runs; default CUDA when present.

    Returns:
        Per image `[columns * rows, 2]` float64 pixel corners in OpenCV's row-major order, or None where the
        board was not found. Checkerboard: the whole board; corner 0 is next to a dark outer square when
        `columns + rows` is odd (use such a board for rigs: the order is then the same in every camera).
        ChArUco: the corners seen (NaN rows for the others; at least 8, next to 2 decoded markers), row `i` is
        OpenCV's corner id `i` in every camera.
    """
    size = _board_size(board)
    gray = _gray(images, resolve_device(device), "images", one_ok=True)
    return _charuco.find(gray, board) if isinstance(board, Charuco) else _board.find(gray, size)


def _model_list(model: BoardModel | Sequence[BoardModel], n: int) -> list[str]:
    models: list[str] = [model] * n if isinstance(model, str) else [str(m) for m in model]
    if len(models) != n:
        msg = f"model: one per camera ({n}), got {len(models)}"
        raise InputError(msg)
    for m in models:
        if m not in ("pinhole", "radtan", "opencv", "kb4"):
            msg = f"model must be 'pinhole', 'radtan', 'opencv' or 'kb4', got {m!r}"
            raise InputError(msg)
    return models


def _camera(model: str, intr: torch.Tensor, size: tuple[int, int]) -> Camera:
    v = intr.tolist()
    coeffs = v[4:8] if model == "radtan" else v[4:]
    return camera(sv.CAMERA_IDS["opencv" if model == "radtan" else model], size[1], size[0], *v[:4], *coeffs)


def _solve_rig(  # noqa: PLR0915 - the staged solve
    corners: list[list[np.ndarray | None]], models: list[str], sizes: list[tuple[int, int]], obj: np.ndarray
) -> tuple[sv.Problem, sv.State, torch.Tensor, np.ndarray]:
    """Calibrate cameras (and their poses) from per-camera, per-view corners; returns the problem, state, `H`, used."""
    n_cams, n_views = len(corners), len(corners[0])
    used = np.array([[corners[c][v] is not None for c in range(n_cams)] for v in range(n_views)])
    proj = ["opencv" if m == "radtan" else m for m in models]
    objt = torch.from_numpy(obj).to(torch.float64)
    intr, cam_r, cam_t = (
        [],
        torch.eye(3, dtype=torch.float64).repeat(n_cams, 1, 1),
        torch.zeros(n_cams, 3, dtype=torch.float64),
    )
    single: list[tuple[torch.Tensor, torch.Tensor, np.ndarray]] = []
    h = torch.zeros(0)
    for c in range(n_cams):
        views = np.flatnonzero(used[:, c])
        if len(views) < _MIN_VIEWS:
            msg = f"camera {c}: the board was found in {len(views)} of {n_views} images; at least {_MIN_VIEWS} needed"
            raise InputError(msg)
        uv = torch.from_numpy(np.stack([corners[c][v] for v in views]))
        k0 = sv.init_camera(proj[c], objt, uv, sizes[c])
        r0, t0 = sv.view_poses(proj[c], k0, objt, uv)
        prob = sv.Problem([proj[c]], [sizes[c]], objt, uv, torch.zeros(len(views), dtype=torch.long),
                          torch.arange(len(views)))  # fmt: skip
        st = sv.State([k0], torch.eye(3, dtype=torch.float64)[None], torch.zeros(1, 3, dtype=torch.float64), r0, t0)
        for stage in ("first", "all"):
            fixed = _fixed(prob, [models[c]], len(views), first_only=stage == "first")
            st, h = sv.refine(prob, st, fixed=fixed)
        st, prob, keep, h = _drop_outliers(prob, st, h, [models[c]], len(views))
        used[views[~keep], c] = False
        intr.append(st.intr[0])
        single.append((st.view_r, st.view_t, views[keep]))
    for c in range(1, n_cams):  # camera pose from the views both cameras see
        r0s, t0s, v0 = single[0]
        rcs, tcs, vc = single[c]
        common, i0, ic = np.intersect1d(v0, vc, return_indices=True)
        if len(common) == 0:
            msg = f"camera {c} sees the board in no image where camera 0 sees it; the rig is not connected"
            raise InputError(msg)
        rel_r = rcs[ic] @ r0s[i0].transpose(1, 2)
        rel_t = tcs[ic] - (rel_r @ t0s[i0, :, None])[..., 0]
        cam_r[c], cam_t[c] = sv.mean_rotation(rel_r), rel_t.median(0).values
    seen = used.any(1)
    view_ids = np.flatnonzero(seen)
    remap = -np.ones(n_views, dtype=np.int64)
    remap[view_ids] = np.arange(len(view_ids))
    view_r = torch.eye(3, dtype=torch.float64).repeat(len(view_ids), 1, 1)
    view_t = torch.zeros(len(view_ids), 3, dtype=torch.float64)
    for c in reversed(range(n_cams)):  # camera 0 last: its own estimate wins where it sees the board
        rcs, tcs, vc = single[c]
        idx = torch.from_numpy(remap[vc])
        view_r[idx] = cam_r[c].T @ rcs
        view_t[idx] = (tcs - cam_t[c]) @ cam_r[c]
    obs = [(c, v) for v in view_ids for c in range(n_cams) if used[v, c]]
    uv = torch.from_numpy(np.stack([corners[c][v] for c, v in obs]))
    cam_idx = torch.tensor([c for c, _ in obs])
    view_idx = torch.from_numpy(remap[[v for _, v in obs]])
    prob = sv.Problem(proj, sizes, objt, uv, cam_idx, view_idx)
    st = sv.State(intr, cam_r, cam_t, view_r, view_t)
    fixed = _fixed(prob, models, len(view_ids), first_only=False)
    if n_cams > 1:
        st, h = sv.refine(prob, st, fixed=fixed)
    return prob, st, h, used  # one camera: `h` of its own (converged) solve


def _fixed(prob: sv.Problem, models: list[str], n_views: int, *, first_only: bool) -> torch.Tensor:
    """Fixed columns: padded / unused coefficients, `k3` of `radtan`, all but `k1` in the first stage."""
    n_cams = len(models)
    width = max(4 + sv.COEFFICIENTS[m] for m in prob.model)
    total = n_cams * width + 6 * (n_cams - 1) + 6 * n_views
    fixed = torch.zeros(total, dtype=torch.bool)
    for c, m in enumerate(models):
        base = c * width + 4
        if m == "radtan":
            fixed[base + 4] = True
        if first_only:
            fixed[base + 1 : base + sv.COEFFICIENTS[prob.model[c]]] = True
    return fixed


def _drop_outliers(
    prob: sv.Problem, st: sv.State, h: torch.Tensor, models: list[str], n_views: int
) -> tuple[sv.State, sv.Problem, np.ndarray, torch.Tensor]:
    """Leave out views whose RMS is far above the median (a misdetected board), with a warning; re-solve."""
    r, _ = sv.residuals(prob, st, jacobian=False)
    rms = _rms(r.square().sum(-1), prob.uv, -1).numpy()
    keep = (rms <= max(_OUTLIER * float(np.median(rms)), 1.0)) | (rms <= 1.0)
    if keep.all() or keep.sum() < _MIN_VIEWS:
        return st, prob, np.ones(n_views, dtype=bool), h
    bad = np.flatnonzero(~keep)
    warnings.warn(
        f"left out {len(bad)} view(s) with a reprojection error far above the others "
        f"({', '.join(f'{rms[i]:.2f}' for i in bad)} px vs median {np.median(rms):.2f} px)",
        UserWarning,
        stacklevel=4,
    )
    k = torch.from_numpy(keep)
    prob = sv.Problem(prob.model, prob.sizes, prob.obj, prob.uv[k], prob.cam[k], torch.arange(int(k.sum())))
    st = sv.State(st.intr, st.cam_r, st.cam_t, st.view_r[k], st.view_t[k])
    st, h = sv.refine(prob, st, fixed=_fixed(prob, models, int(k.sum()), first_only=False))
    return st, prob, keep, h


def _rms(e2: torch.Tensor, uv: torch.Tensor, dim: int | None = None) -> torch.Tensor:
    """RMS of the squared errors `e2 [O, N]` over the corners seen (`uv` finite), per view (`dim=-1`) or all."""
    seen = torch.isfinite(uv).all(-1).to(e2.dtype)
    if dim is None:
        return (e2.sum() / seen.sum().clamp_min(1)).sqrt()
    return (e2.sum(dim) / seen.sum(dim).clamp_min(1)).sqrt()


def _object_points(board: Board, square: float | None) -> np.ndarray:
    if isinstance(board, Charuco):
        if square is not None:
            msg = "square: a Charuco board has its own square (and marker) size; leave square out"
            raise InputError(msg)
        return board.object_points()
    try:
        sq = float(square)  # ty: ignore[invalid-argument-type]
    except (TypeError, ValueError):
        sq = float("nan")
    if not np.isfinite(sq) or sq <= 0:
        msg = f"square must be the positive side length of one square, got {square!r}"
        raise InputError(msg)
    cols, rows = board
    v, u = np.mgrid[:rows, :cols]
    return np.stack((u.ravel() * sq, v.ravel() * sq, np.zeros(cols * rows)), -1)


def calibrate_board(
    images: Images,
    board: Board,
    square: float | None = None,
    *,
    model: BoardModel = "opencv",
    device: str | torch.device | None = None,
) -> BoardCalibration:
    """Calibrate one camera from photos of a checkerboard or a ChArUco board (Zhang's method + Levenberg-Marquardt).

    Args:
        images: 3 or more photos (paths, arrays, a `[N, ...]` batch or a folder; one size) of a flat board in
            different poses, tilted, covering the corners of the image too.
        board: `(columns, rows)` of inner corners (a board of 10 x 7 squares is `(9, 6)`), or a `Charuco` (its
            corners count where only part of the board is seen: better coverage of the image corners).
        square: Checkerboard: side length of one square, in the unit wanted for the translations (e.g. metres);
            leave it out for a `Charuco`.
        model: `"opencv"` (`k1 k2 p1 p2 k3`, as `cv2.calibrateCamera`), `"radtan"` (`k1 k2 p1 p2`: `k3` fixed at
            0, Kalibr / `CALIB_FIX_K3`, fewer views needed), `"pinhole"` (no distortion) or `"kb4"`
            (fisheye, `cv2.fisheye.calibrate`).
        device: Where the corner detection runs; the solve runs in float64 on the CPU.

    Returns:
        The calibration; views whose error is far above the others are left out with a `UserWarning`.

    Raises:
        InputError: Fewer than 3 images with the board, a bad board / square / model, images of different sizes.
    """
    out = _calibrate([images], board, square, model, device, single=True)
    assert isinstance(out, BoardCalibration)  # noqa: S101 - single=True
    return out


def calibrate_rig(
    cameras: Sequence[Images],
    board: Board,
    square: float | None = None,
    *,
    model: BoardModel | Sequence[BoardModel] = "opencv",
    device: str | torch.device | None = None,
) -> RigCalibration:
    """Calibrate a stereo pair or a multi-camera rig from synchronised checkerboard photos.

    Args:
        cameras: Per camera the photos (as `calibrate_board`), the same number for each camera: photo `i` of every
            camera is taken at the same moment. Not every camera has to see the board in every photo, but each
            needs 3 or more photos with the board and at least one shared with camera 0.
        board: `(columns, rows)` of inner corners; use one with `columns + rows` odd (e.g. `(9, 6)`), so the
            corner order is the same in all cameras. Or a `Charuco`: the markers name the corners, and each
            camera may see a different part of the board.
        square: Checkerboard: side length of one square; the translations come out in this unit (metres for
            `stereo.geometry`). Leave it out for a `Charuco` (its unit counts).
        model: One model for all cameras or one per camera (see `calibrate_board`).
        device: Where the corner detection runs.

    Returns:
        Cameras, their poses relative to camera 0 and the errors; `.stereo()` gives a `StereoRig`.

    Raises:
        InputError: Fewer than 2 cameras, different photo counts, a camera with too few boards, a camera sharing
            no photo with camera 0.
    """
    if isinstance(cameras, (str, os.PathLike, np.ndarray, torch.Tensor)) or len(cameras) < 2:  # noqa: PLR2004
        msg = "cameras must be a list of 2 or more photo sets (folders or lists), one per camera"
        raise InputError(msg)
    out = _calibrate(list(cameras), board, square, model, device, single=False)
    assert isinstance(out, RigCalibration)  # noqa: S101 - single=False
    return out


def _calibrate(  # noqa: PLR0913 - the shared body of both entry points
    sets: list[Images],
    board: Board,
    square: float | None,
    model: BoardModel | Sequence[BoardModel],
    device: str | torch.device | None,
    *,
    single: bool,
) -> BoardCalibration | RigCalibration:
    size = _board_size(board)
    obj = _object_points(board, square)
    models = _model_list(model, len(sets))
    dev = resolve_device(device)
    seconds: dict[str, float] = {"load": 0.0, "detect": 0.0}
    corners, sizes = [], []
    for i, images in enumerate(sets):
        t0 = time.perf_counter()
        gray = _gray(images, dev, "images" if single else f"camera {i} photos")
        t1 = time.perf_counter()
        corners.append(_charuco.find(gray, board) if isinstance(board, Charuco) else _board.find(gray, size))
        sizes.append((int(gray.shape[-2]), int(gray.shape[-1])))
        seconds["load"] += t1 - t0
        seconds["detect"] += time.perf_counter() - t1
    return from_corners(corners, sizes, size, obj, models, seconds, single=single)


def from_corners(  # noqa: PLR0913, PLR0917 - the detections and the setup
    corners: list[list[np.ndarray | None]],
    sizes: list[tuple[int, int]],
    board: tuple[int, int],
    obj: np.ndarray,
    models: list[str],
    seconds: dict[str, float] | None = None,
    *,
    single: bool,
) -> BoardCalibration | RigCalibration:
    """The solve of `calibrate_board` / `calibrate_rig` on given corners.

    Corners per camera, per view (NaN rows: not seen); `sizes` (h, w).
    """
    seconds = dict(seconds or {})
    n = board[0] * board[1]
    for cam in corners:
        for c in cam:
            if c is not None and np.shape(c) != (n, 2):
                msg = f"corners must be [{n}, 2] per view, got {np.shape(c)}"
                raise InputError(msg)
    counts = {len(c) for c in corners}
    if len(counts) > 1:
        msg = f"every camera needs the same number of photos (synchronised), got {[len(c) for c in corners]}"
        raise InputError(msg)
    corners = [[None if c is None else np.asarray(c, dtype=np.float64) for c in cam] for cam in corners]
    t0 = time.perf_counter()
    prob, st, h, used = _solve_rig(corners, models, sizes, obj)
    r, _ = sv.residuals(prob, st, jacobian=False)
    e2 = r.square().sum(-1)  # [O, N], 0 for corners not seen
    seconds["solve"] = time.perf_counter() - t0
    cams = [_camera(m, st.intr[c], sizes[c]) for c, m in enumerate(models)]
    rms = float(_rms(e2, prob.uv))
    if single:
        return BoardCalibration(
            camera=cams[0],
            model=models[0],
            rms=rms,
            view_rms=_rms(e2, prob.uv, -1).numpy(),
            used=used[:, 0],
            corners=corners[0],
            rotations=st.view_r.numpy(),
            translations=st.view_t.numpy(),
            std=_std(prob, h, models[0], e2),
            seconds=seconds,
        )
    cam_rms = np.array([float(_rms(e2[prob.cam == c], prob.uv[prob.cam == c])) for c in range(len(corners))])
    return RigCalibration(cams, st.cam_r.numpy(), st.cam_t.numpy(), rms, cam_rms, used, corners, seconds)


def _std(prob: sv.Problem, h: torch.Tensor, model: str, e2: torch.Tensor) -> dict[str, float]:
    """One-sigma intrinsics from `sigma^2 H^-1` over the free parameters."""
    width = 4 + sv.COEFFICIENTS[prob.model[0]]
    n_coef = 4 if model == "radtan" else sv.COEFFICIENTS[prob.model[0]]
    names = ["fx", "fy", "cx", "cy", *(("k1", "k2", "p1", "p2", "k3")[:n_coef] if prob.model[0] == "opencv" else
                                       ("k1", "k2", "k3", "k4")[:n_coef])]  # fmt: skip
    free = torch.ones(h.shape[0], dtype=torch.bool)
    free[4 + n_coef : width] = False
    hf = h[free][:, free]
    dof = max(int(torch.isfinite(prob.uv).all(-1).sum()) * 2 - int(free.sum()), 1)
    sigma2 = float(e2.sum()) / dof
    try:
        cov = linalg.inv(hf) * sigma2
    except torch.linalg.LinAlgError:
        return dict.fromkeys(names, float("nan"))
    d = cov.diagonal()[: len(names)].clamp_min(0).sqrt().tolist()
    return dict(zip(names, d, strict=True))
