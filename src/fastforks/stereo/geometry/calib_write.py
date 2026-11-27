"""Calibration file writers: the formats `read_calib` reads, for a camera, a stereo rig or a multi-camera rig.

| format | single camera | stereo rig | rig of N cameras |
|---|---|---|---|
| `opencv` | `camera_matrix`, `distortion_coefficients` (FileStorage YAML) | `K1 D1 K2 D2 R T` | - |
| `ros` | `camera_info` YAML | - (one file per camera) | - |
| `kalibr` | `cam0` | `cam0`, `cam1` with `T_cn_cnm1` | `cam0 ... camN` |

Models: `pinhole`, `pinhole-opencv` (OpenCV `k1 k2 p1 p2 [k3]`; Kalibr `radtan` takes `k1 k2 p1 p2` only) and
`kb4` (`distortion_model: fisheye` / ROS `equidistant` / Kalibr `equidistant`). A camera that a format cannot store
raises `InputError` instead of being written approximately.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

from fastforks._core.errors import InputError
from fastforks.stereo.geometry.cameras import KB4, Camera, Pinhole, PinholeOpenCV
from fastforks.stereo.geometry.rig import StereoRig

if TYPE_CHECKING:
    import os
    from collections.abc import Sequence

WriteFormat = Literal["opencv", "ros", "kalibr"]


def _distortion(cam: Camera, fmt: str) -> tuple[str, list[float]]:
    """`(model name in fmt, coefficients)`."""
    if isinstance(cam, Pinhole):
        return {"opencv": "plumb_bob", "ros": "plumb_bob", "kalibr": "none"}[fmt], [] if fmt == "kalibr" else [0.0] * 5
    if isinstance(cam, KB4):
        return {"opencv": "fisheye", "ros": "equidistant", "kalibr": "equidistant"}[fmt], [
            cam.k1,
            cam.k2,
            cam.k3,
            cam.k4,
        ]
    if isinstance(cam, PinholeOpenCV):
        c = [float(v) for v in cam.coefficients]
        n = max([5] + [i + 1 for i, v in enumerate(c) if v != 0])
        if fmt == "kalibr":
            if n > 4 and any(c[4:]):  # noqa: PLR2004 - radtan has k1 k2 p1 p2
                msg = (
                    "Kalibr radtan stores k1 k2 p1 p2 only; this camera has k3 or more (calibrate with model='radtan')"
                )
                raise InputError(msg)
            return "radtan", c[:4]
        if n > 8:  # noqa: PLR2004 - rational 8 is the largest common file layout
            msg = "thin prism / tilt coefficients are not written; use a camera with k1..k6 p1 p2 only"
            raise InputError(msg)
        n = 5 if n <= 5 else 8  # noqa: PLR2004
        return ("plumb_bob" if n == 5 else "rational_polynomial"), c[:n]  # noqa: PLR2004
    msg = f"cannot write a {cam.model_id} camera (pinhole, pinhole-opencv and kb4 are supported)"
    raise InputError(msg)


def _k(cam: Camera) -> list[float]:
    return [cam.fx, 0.0, cam.cx, 0.0, cam.fy, cam.cy, 0.0, 0.0, 1.0]


def _num(v: float) -> str:
    return repr(float(v))


def _cv_matrix(name: str, values: Sequence[float] | np.ndarray, rows: int, cols: int) -> str:
    data = ", ".join(_num(v) for v in values)
    return f"{name}: !!opencv-matrix\n   rows: {rows}\n   cols: {cols}\n   dt: d\n   data: [ {data} ]\n"


def _opencv(calib: Camera | StereoRig) -> str:
    out = "%YAML:1.0\n---\n"
    if isinstance(calib, StereoRig):
        models = {_distortion(calib.left, "opencv")[0] == "fisheye", _distortion(calib.right, "opencv")[0] == "fisheye"}
        if len(models) > 1:
            msg = "an OpenCV stereo file has one distortion model; both cameras must be fisheye or not"
            raise InputError(msg)
        if (calib.left.width, calib.left.height) != (calib.right.width, calib.right.height):
            msg = "an OpenCV stereo file has one image size; the cameras differ"
            raise InputError(msg)
        out += f"image_width: {calib.left.width}\nimage_height: {calib.left.height}\n"
        if models == {True}:
            out += "distortion_model: fisheye\n"
        for i, cam in ((1, calib.left), (2, calib.right)):
            d = _distortion(cam, "opencv")[1]
            out += _cv_matrix(f"K{i}", _k(cam), 3, 3) + _cv_matrix(f"D{i}", d, 1, len(d))
        return out + _cv_matrix("R", calib.R.ravel(), 3, 3) + _cv_matrix("T", calib.T, 3, 1)
    model, d = _distortion(calib, "opencv")
    out += f"image_width: {calib.width}\nimage_height: {calib.height}\n"
    if model == "fisheye":
        out += "distortion_model: fisheye\n"
    return out + _cv_matrix("camera_matrix", _k(calib), 3, 3) + _cv_matrix("distortion_coefficients", d, 1, len(d))


def _ros(cam: Camera, name: str) -> str:
    model, d = _distortion(cam, "ros")
    p = [cam.fx, 0.0, cam.cx, 0.0, 0.0, cam.fy, cam.cy, 0.0, 0.0, 0.0, 1.0, 0.0]

    def block(key: str, values: Sequence[float] | np.ndarray, rows: int, cols: int) -> str:
        return f"{key}:\n  rows: {rows}\n  cols: {cols}\n  data: [{', '.join(_num(v) for v in values)}]\n"

    return (
        f"image_width: {cam.width}\nimage_height: {cam.height}\ncamera_name: {name}\n"
        + block("camera_matrix", _k(cam), 3, 3)
        + f"distortion_model: {model}\n"
        + block("distortion_coefficients", d, 1, len(d))
        + block("rectification_matrix", np.eye(3).ravel(), 3, 3)
        + block("projection_matrix", p, 3, 4)
    )


def _kalibr(cams: Sequence[Camera], poses: np.ndarray) -> str:
    out = ""
    for i, cam in enumerate(cams):
        model, d = _distortion(cam, "kalibr")
        out += f"cam{i}:\n"
        if i:
            rel = poses[i] @ np.linalg.inv(poses[i - 1])  # T_cn_cnm1: camera i-1 coordinates to camera i
            out += "  T_cn_cnm1:\n" + "".join(f"  - [{', '.join(_num(v) for v in row)}]\n" for row in rel)
        out += (
            f"  camera_model: pinhole\n  intrinsics: [{', '.join(_num(v) for v in (cam.fx, cam.fy, cam.cx, cam.cy))}]\n"
            f"  distortion_model: {model}\n  distortion_coeffs: [{', '.join(_num(v) for v in d)}]\n"
            f"  resolution: [{cam.width}, {cam.height}]\n"
        )
    return out


def write_calib(
    path: str | os.PathLike[str],
    calib: Camera | StereoRig | Sequence[Camera],
    format: WriteFormat = "opencv",  # noqa: A002 - the name read_calib uses
    *,
    poses: np.ndarray | None = None,
    name: str = "camera",
) -> Path:
    """Write a camera, a stereo rig or a multi-camera rig as a calibration file.

    `read_calib` (and the tool the format comes from) reads it back.

    Args:
        path: Output file (written atomically).
        calib: A camera (`opencv`, `ros`, `kalibr`), a `StereoRig` (`opencv`, `kalibr`) or a list of cameras with
            `poses` (`kalibr`).
        format: `"opencv"` (`cv2.FileStorage` YAML), `"ros"` (`camera_info` YAML) or `"kalibr"` (`camchain.yaml`).
        poses: `[N, 4, 4]` camera-from-camera-0 transforms of a list of cameras (`poses[0]` the identity).
        name: `camera_name` of a ROS file.

    Returns:
        The path written.

    Raises:
        InputError: A combination the format cannot store (see the module table), a camera model it has no name
            for, or a coefficient it would drop.
    """
    if format not in ("opencv", "ros", "kalibr"):
        msg = f"format must be 'opencv', 'ros' or 'kalibr', got {format!r}"
        raise InputError(msg)
    if isinstance(calib, Camera):
        text = {"opencv": _opencv, "ros": lambda c: _ros(c, name), "kalibr": lambda c: _kalibr([c], np.eye(4)[None])}[
            format
        ](calib)
    elif isinstance(calib, StereoRig):
        if format == "ros":
            msg_0 = "ROS camera_info holds one camera; write the left and the right camera separately"
            raise InputError(msg_0)
        rel = np.eye(4)
        rel[:3, :3], rel[:3, 3] = calib.R, calib.T
        text = _opencv(calib) if format == "opencv" else _kalibr([calib.left, calib.right], np.stack((np.eye(4), rel)))
    else:
        cams = list(calib)
        if format != "kalibr":
            msg_0 = f"a rig of {len(cams)} cameras is written as 'kalibr' only (opencv / ros: one or two)"
            raise InputError(msg_0)
        if poses is None or np.shape(poses) != (len(cams), 4, 4):
            msg_0 = f"a rig needs poses [{len(cams)}, 4, 4] (camera from camera 0)"
            raise InputError(msg_0)
        if not all(isinstance(c, Camera) for c in cams):
            msg_0 = "calib must be a camera, a StereoRig or a list of cameras"
            raise InputError(msg_0)
        text = _kalibr(cams, np.asarray(poses, dtype=np.float64))
    out = Path(path)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(out)
    return out
