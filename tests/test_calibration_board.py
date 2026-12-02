"""Checkerboard calibration on rendered boards with exact corners (`tests/boards.py`): the analytic Jacobians, the
detector (order, sub-pixel accuracy, misses), camera and rig recovery, the calibration writers and bad input.

Everything runs on the CPU at 320 x 240; `tools/bench_calibration.py` has the 1280 x 960 accuracy vs OpenCV.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
import torch
from PIL import Image

import boards
from fastforks._core.cli import main
from fastforks._core.errors import InputError
from fastforks.calibration import _solve as sv
from fastforks.calibration import board as cb
from fastforks.calibration import calibrate_board, calibrate_rig, find_board
from fastforks.stereo.geometry import read_calib, write_calib
from fastforks.stereo.geometry.calib_formats import _ros_camera
from fastforks.stereo.geometry.cameras import camera
from fastforks.stereo.geometry.rig import StereoRig

BOARD = (9, 6)
SQ = 0.025
CAMS = {
    "opencv": camera("pinhole-opencv", 320, 240, 260, 258, 161, 121, -0.2, 0.05, 0.001, -0.0005, 0.0),
    "kb4": camera("kb4", 320, 240, 125, 125, 160.5, 119.5, 0.04, -0.01, 0.002, -0.001),
    "pinhole": camera("pinhole", 320, 240, 270, 270, 159, 122),
}


@pytest.fixture(scope="module")
def shots() -> dict[str, tuple[list[np.ndarray], list[np.ndarray]]]:
    out = {}
    for name, cam in CAMS.items():
        imgs, gt, _ = boards.views(cam, BOARD, SQ, 8, seed=5, min_spacing=5.0)
        out[name] = (imgs, gt)
    return out


@pytest.mark.parametrize(
    ("model", "intr"),
    [
        ("pinhole", [300.0, 290.0, 160.0, 120.0]),
        ("opencv", [300.0, 290.0, 160.0, 120.0, -0.2, 0.05, 0.002, -0.001, 0.01]),
        ("kb4", [200.0, 199.0, 160.0, 120.0, 0.05, -0.01, 0.003, -0.001]),
    ],
)
def test_projection_jacobians_match_finite_differences(model: str, intr: list[float]) -> None:
    g = torch.Generator().manual_seed(0)
    p = torch.rand(50, 3, generator=g, dtype=torch.float64) * torch.tensor([1.6, 1.2, 1.0]) - torch.tensor(
        [0.8, 0.6, -0.5]
    )
    p[0, :2] = 1e-12  # on the optical axis
    k = torch.tensor(intr, dtype=torch.float64)
    _, dk, dp = sv.project(model, k, p)
    eps = 1e-6
    for i in range(len(intr)):
        e = torch.zeros_like(k)
        e[i] = eps
        num = (sv.project(model, k + e, p)[0] - sv.project(model, k - e, p)[0]) / (2 * eps)
        torch.testing.assert_close(dk[..., i], num, atol=1e-5, rtol=1e-5)
    for i in range(3):
        e = torch.zeros(3, dtype=torch.float64)
        e[i] = eps
        num = (sv.project(model, k, p + e)[0] - sv.project(model, k, p - e)[0]) / (2 * eps)
        torch.testing.assert_close(dp[..., i], num, atol=1e-4, rtol=1e-5)


def test_residual_jacobian_matches_finite_differences() -> None:
    """Two cameras (intrinsics, camera-1 pose, view poses) through `_apply`'s left-multiplied updates."""
    g = torch.Generator().manual_seed(1)
    obj = torch.from_numpy(boards.object_points((4, 3), 0.1))
    rv = torch.stack([sv.rodrigues(0.3 * torch.randn(3, generator=g, dtype=torch.float64)) for _ in range(2)])
    tv = torch.tensor([[-0.1, -0.1, 1.0], [0.0, -0.05, 1.3]], dtype=torch.float64)
    st = sv.State(
        [torch.tensor([300.0, 300, 160, 120, -0.1, 0.02, 0.001, 0.0, 0.0], dtype=torch.float64),
         torch.tensor([280.0, 285, 158, 122, 0.03, -0.01, 0.002, 0.001], dtype=torch.float64)],
        torch.stack((torch.eye(3, dtype=torch.float64),
                     sv.rodrigues(torch.tensor([0.0, 0.05, 0.01], dtype=torch.float64)))),
        torch.tensor([[0.0, 0, 0], [-0.1, 0.0, 0.01]], dtype=torch.float64),
        rv, tv,
    )  # fmt: skip
    uv = torch.zeros(4, 12, 2, dtype=torch.float64)
    prob = sv.Problem(
        ["opencv", "kb4"], [(240, 320)] * 2, obj, uv, torch.tensor([0, 1, 0, 1]), torch.tensor([0, 0, 1, 1])
    )
    _r, jac = sv.residuals(prob, st, jacobian=True)
    assert jac is not None
    cols, total = sv._columns(prob, 2, 9)
    width = 9
    eps = 1e-6
    for col in range(total):
        d = torch.zeros(total, dtype=torch.float64)
        d[col] = eps
        num = (sv.residuals(prob, sv._apply(st, d, width), jacobian=False)[0]
               - sv.residuals(prob, sv._apply(st, -d, width), jacobian=False)[0]) / (2 * eps)  # fmt: skip
        ana = (jac * (cols == col)[:, None, None, :].to(jac.dtype)).sum(-1)
        torch.testing.assert_close(ana, num, atol=2e-4, rtol=1e-4, msg=f"column {col}")


@pytest.mark.parametrize("name", ["opencv", "kb4", "pinhole"])
def test_find_board_order_and_subpixel_accuracy(shots: dict, name: str) -> None:
    imgs, gt = shots[name]
    found = find_board(imgs, BOARD, device="cpu")
    assert all(f is not None for f in found)
    err = np.concatenate([np.linalg.norm(f - g, axis=1) for f, g in zip(found, gt, strict=True)])
    assert err.mean() < 0.15, err.mean()
    assert err.max() < 0.6, err.max()


def test_find_board_misses_and_inputs(shots: dict) -> None:
    imgs, gt = shots["opencv"]
    blank = np.full((240, 320), 128, np.uint8)
    noise = np.random.default_rng(0).integers(0, 255, (240, 320), dtype=np.uint8)
    out = find_board([blank, noise, imgs[0]], BOARD, device="cpu")
    assert out[0] is None
    assert out[1] is None
    assert out[2] is not None
    assert find_board([imgs[0]], (8, 6), device="cpu") == [None]  # the wrong size: not a partial board
    rgba = np.dstack([imgs[1]] * 3 + [np.full_like(imgs[1], 255)])
    rgb = find_board([rgba], BOARD, device="cpu")[0]
    assert rgb is not None
    np.testing.assert_allclose(rgb, find_board([imgs[1]], BOARD, device="cpu")[0], atol=2e-3)
    odd = np.pad(imgs[2], ((0, 3), (0, 5)), mode="edge")  # 243 x 325
    got = find_board(odd[None], BOARD, device="cpu")[0]
    assert got is not None
    assert np.linalg.norm(got - gt[2], axis=1).mean() < 0.15


def test_find_board_ignores_background_clutter(shots: dict) -> None:
    """Saddle-like texture around the board (a real room): mutual, equally spaced links keep the grid on the board."""
    imgs, gt = shots["opencv"]
    rng = np.random.default_rng(1)
    out = []
    for img in imgs[:4]:
        tex = np.kron(rng.integers(20, 235, (40, 54)), np.ones((6, 6)))[:240, :320].astype(np.uint8)
        background = np.abs(img.astype(np.int16) - 128) < 4
        out.append(np.where(background, tex, img))
    for got, g in zip(find_board(out, BOARD, device="cpu"), gt[:4], strict=True):
        assert got is not None
        err = np.linalg.norm(got - g, axis=1)
        assert err.mean() < 0.2
        assert err.max() < 1.0  # outer corners: the refinement window reaches the texture


@pytest.mark.parametrize("model", ["opencv", "radtan", "kb4", "pinhole"])
def test_calibrate_board_recovers_the_camera(shots: dict, model: str) -> None:
    name = {"radtan": "opencv"}.get(model, model)
    true = CAMS[name]
    cal = calibrate_board(shots[name][0], BOARD, SQ, model=model, device="cpu")  # type: ignore[arg-type]
    assert cal.used.all()
    assert cal.rms < 0.2, cal.rms
    assert abs(cal.camera.fx / true.fx - 1) < 0.01
    # 8 small views leave k1 / k2 / fx correlated: 0.05 px of corner noise alone moves the opencv camera by 0.35 px
    limit = {"opencv": 0.6, "radtan": 0.6, "kb4": 0.25}.get(model, 0.15)
    assert boards.camera_error(true, cal.camera, shots[name][1])[0] < limit
    assert cal.K.shape == (3, 3)
    assert len(cal.distortion) == {"opencv": 5, "radtan": 4, "kb4": 4, "pinhole": 0}[model]
    assert cal.rotations.shape == (8, 3, 3)
    assert np.isfinite(list(cal.std.values())).all()
    assert cal.std["fx"] < 3


def test_calibrate_rig_recovers_the_pose(tmp_path: pytest.TempPathFactory) -> None:
    c1 = camera("pinhole-opencv", 320, 240, 255, 256, 158, 119, -0.18, 0.04, -0.001, 0.0004, 0.0)
    rot = boards.rotation([0.1, 1, 0.05], math.radians(4))
    t = np.array([-0.12, 0.003, 0.002])
    imgs, _ = boards.rig_views([CAMS["opencv"], c1], [(np.eye(3), np.zeros(3)), (rot, t)], BOARD, SQ, 6, seed=3)
    rig = calibrate_rig(imgs, BOARD, SQ, model="radtan", device="cpu")
    assert rig.rms < 0.2
    angle = math.degrees(math.acos(np.clip((np.trace(rig.rotations[1].T @ rot) - 1) / 2, -1, 1)))
    assert angle < 0.3
    np.testing.assert_allclose(rig.translations[1], t, atol=3e-3)
    stereo = rig.stereo()
    assert isinstance(stereo, StereoRig)
    back = read_calib(rig.save(tmp_path / "stereo.yaml"))  # type: ignore[operator]
    assert isinstance(back, StereoRig)
    np.testing.assert_allclose(back.T, stereo.T)
    assert back.left == stereo.left
    kal = read_calib(rig.save(tmp_path / "camchain.yaml", "kalibr"))  # type: ignore[operator]
    assert isinstance(kal, StereoRig)
    np.testing.assert_allclose(kal.R, stereo.R, atol=1e-12)


def test_outlier_view_is_left_out_with_a_warning(shots: dict) -> None:
    _imgs, gt = shots["opencv"]
    corners = [g + np.random.default_rng(i).normal(0, 0.05, g.shape) for i, g in enumerate(gt)]
    corners[3] = corners[3] + np.random.default_rng(9).normal(0, 6.0, corners[3].shape)
    with pytest.warns(UserWarning, match="left out 1 view"):
        cal = cb.from_corners([corners], [(240, 320)], BOARD, boards.object_points(BOARD, SQ), ["radtan"], single=True)
    assert isinstance(cal, cb.BoardCalibration)
    assert not cal.used[3]
    assert cal.used.sum() == 7
    assert cal.rms < 0.1


@pytest.mark.parametrize("fmt", ["opencv", "ros", "kalibr"])
@pytest.mark.parametrize("name", ["opencv", "kb4", "pinhole"])
def test_write_calib_round_trips(tmp_path: pytest.TempPathFactory, fmt: str, name: str) -> None:
    cam = CAMS[name]
    if fmt == "kalibr" and name == "opencv":
        cam = camera("pinhole-opencv", 320, 240, 260, 258, 161, 121, -0.2, 0.05, 0.001, -0.0005)
    rot, t = boards.rotation([0.2, 1, 0.1], 0.05), np.array([-0.1, 0.002, 0.001])
    if fmt == "ros":  # camera_info holds one camera: read_calib's camera_info parser
        path = write_calib(tmp_path / f"{name}.yaml", cam, fmt)  # type: ignore[operator, arg-type]
        rig = StereoRig(_ros_camera(path.read_text(), path)[0], cam, rot, t)
    else:
        path = write_calib(tmp_path / f"{name}.yaml", StereoRig(cam, cam, rot, t), fmt)  # type: ignore[operator, arg-type]
        rig = read_calib(path)
        assert isinstance(rig, StereoRig)
        np.testing.assert_allclose(rig.R, rot, atol=1e-12)
        np.testing.assert_allclose(rig.T, t, atol=1e-12)
    assert isinstance(rig, StereoRig)
    back = rig.left
    assert back.model_id == cam.model_id
    np.testing.assert_allclose(back.coefficients, cam.coefficients)
    assert (back.fx, back.fy, back.cx, back.cy, back.width, back.height) == (
        cam.fx, cam.fy, cam.cx, cam.cy, cam.width, cam.height
    )  # fmt: skip


def test_opencv_reads_our_files(tmp_path: pytest.TempPathFactory) -> None:
    cv2 = pytest.importorskip("cv2")
    rig = StereoRig(CAMS["opencv"], CAMS["opencv"], boards.rotation([0, 1, 0], 0.05), np.array([-0.1, 0.0, 0.002]))
    path = write_calib(tmp_path / "s.yaml", rig)  # type: ignore[operator]
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    np.testing.assert_allclose(fs.getNode("T").mat().ravel(), rig.T)
    np.testing.assert_allclose(fs.getNode("D1").mat().ravel(), [-0.2, 0.05, 0.001, -0.0005, 0.0])
    assert fs.getNode("image_width").real() == 320
    fs.release()


def test_write_calib_refuses_what_a_format_cannot_store(tmp_path: pytest.TempPathFactory) -> None:
    k3 = camera("pinhole-opencv", 320, 240, 260, 258, 161, 121, -0.2, 0.05, 0.001, -0.0005, 0.01)
    with pytest.raises(InputError, match="radtan"):
        write_calib(tmp_path / "a.yaml", k3, "kalibr")  # type: ignore[operator]
    with pytest.raises(InputError, match="one camera"):
        write_calib(tmp_path / "b.yaml", StereoRig(k3, k3, np.eye(3), np.array([-0.1, 0, 0])), "ros")  # type: ignore[operator]
    with pytest.raises(InputError, match="kalibr"):
        write_calib(tmp_path / "c.yaml", [k3, k3, k3], "opencv")  # type: ignore[operator]
    with pytest.raises(InputError, match="format"):
        write_calib(tmp_path / "d.yaml", k3, "colmap")  # type: ignore[operator, arg-type]
    assert not list(tmp_path.iterdir())  # type: ignore[attr-defined]


def test_bad_calibration_input(shots: dict) -> None:
    imgs, _ = shots["opencv"]
    blank = np.full((240, 320), 128, np.uint8)
    with pytest.raises(InputError, match="at least 3"):
        calibrate_board([imgs[0], imgs[1], blank, blank], BOARD, SQ, device="cpu")
    with pytest.raises(InputError, match="one size"):
        calibrate_board([imgs[0], np.zeros((100, 100), np.uint8)], BOARD, SQ, device="cpu")
    with pytest.raises(InputError, match="one image"):
        calibrate_board(imgs[0], BOARD, SQ, device="cpu")
    with pytest.raises(InputError, match="square"):
        calibrate_board(imgs, BOARD, 0.0, device="cpu")
    with pytest.raises(InputError, match="board"):
        calibrate_board(imgs, (1, 6), SQ, device="cpu")
    with pytest.raises(InputError, match="model"):
        calibrate_board(imgs, BOARD, SQ, model="fisheye", device="cpu")  # type: ignore[arg-type]
    with pytest.raises(InputError, match="same number"):
        calibrate_rig([imgs, imgs[:5]], BOARD, SQ, device="cpu")
    with pytest.raises(InputError, match="2 or more"):
        calibrate_rig([imgs], BOARD, SQ, device="cpu")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert calibrate_board(np.stack(imgs[:4]), BOARD, SQ, device="cpu").used.all()  # a [N, H, W] batch


def test_cli_calibrate_writes_a_camera(
    shots: dict, tmp_path: pytest.TempPathFactory, capsys: pytest.CaptureFixture
) -> None:
    folder = tmp_path / "views"  # type: ignore[operator]
    folder.mkdir()
    for i, img in enumerate(shots["opencv"][0]):
        Image.fromarray(img).save(folder / f"{i:02d}.png")
    out = tmp_path / "cam.yaml"  # type: ignore[operator]
    args = ["calibrate", str(folder), "--board", "9x6", "--square", "0.025", "--device", "cpu", "--format", "ros"]
    assert main([*args, "-o", str(out)]) == 0
    assert "RMS" in capsys.readouterr().out
    back = _ros_camera(out.read_text(), out)[0]  # camera_info holds one camera
    assert abs(back.fx - CAMS["opencv"].fx) < 2
    with pytest.raises(SystemExit):
        main(["calibrate", str(folder), "--board", "9-6", "--square", "0.025"])
