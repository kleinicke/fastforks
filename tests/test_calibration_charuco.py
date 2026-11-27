"""ChArUco boards: the board image (pixel-equal to OpenCV's), the masked solve (corners not seen are NaN), and on
rendered views (`tests/boards.py`, some partly out of the image) detection, calibration and the CLI.

The rendered tests are `slow` (640 x 480 renders); `tools/bench_calibration.py charuco` has the 1280 x 960 accuracy
vs OpenCV's `CharucoDetector`.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

import boards
from fastforks._core.cli import main
from fastforks._core.errors import InputError
from fastforks.calibration import Charuco, calibrate_board, find_board
from fastforks.calibration import _charuco as ch
from fastforks.calibration import board as cb
from fastforks.stereo.geometry.cameras import camera

CAM = camera("pinhole-opencv", 640, 480, 520, 516, 322, 242, -0.25, 0.08, 0.001, -0.0005, 0.0)
SPEC = Charuco((8, 6), 0.03, 0.022, "4x4_50")


@pytest.mark.parametrize(
    ("squares", "marker", "name", "legacy"),
    [
        ((5, 7), 0.6, "4x4_50", False),
        ((6, 6), 0.75, "5x5_100", True),
        ((11, 8), 0.7, "6x6_250", False),
        ((4, 4), 0.5, "apriltag_36h11", False),
        ((7, 5), 0.7, "aruco_original", True),
    ],
)
def test_board_image_equals_opencv(squares: tuple[int, int], marker: float, name: str, legacy: bool) -> None:  # noqa: FBT001
    cv2 = pytest.importorskip("cv2")
    spec = Charuco(squares, 1.0, marker, name, legacy=legacy)
    key = "DICT_" + name.upper().replace("H", "h") if name.startswith("apriltag") else "DICT_" + name.upper()
    board = cv2.aruco.CharucoBoard(squares, 1.0, marker, cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, key)))
    board.setLegacyPattern(legacy)
    px = 37
    np.testing.assert_array_equal(spec.image(px), board.generateImage((squares[0] * px, squares[1] * px), marginSize=0))
    np.testing.assert_allclose(spec.object_points(), board.getChessboardCorners())


def test_charuco_checks_its_arguments() -> None:
    for kw in ({"squares": (2, 5)}, {"marker": 0.03}, {"marker": 0.0}, {"dictionary": "4x4_7"}):
        with pytest.raises(InputError):
            Charuco(**({"squares": (8, 6), "square": 0.03, "marker": 0.022} | kw))  # ty: ignore[invalid-argument-type]
    with pytest.raises(InputError, match="markers"):
        Charuco((20, 20), 0.03, 0.022, "4x4_50")  # 200 white squares, 50 markers
    assert Charuco((8, 6), 0.03, 0.02, "DICT_4X4_50").corners == (7, 5)
    with pytest.raises(InputError, match="leave square out"):
        calibrate_board(np.zeros((3, 48, 64), np.uint8), SPEC, 0.03, device="cpu")


def test_masked_solve_ignores_unseen_corners() -> None:
    """Exact corners with a third of them NaN (and every third view half outside): the camera comes back exactly,
    the RMS counts only the corners seen."""
    rng = np.random.default_rng(0)
    obj = SPEC.object_points()
    views = []
    for k in range(8):
        r, t = boards.random_pose(CAM, SPEC.corners, SPEC.square, rng)
        uv = np.asarray(CAM.project(obj @ r.T + t)[0], dtype=np.float64)
        uv[rng.random(len(uv)) < 0.3] = np.nan
        if k % 3 == 2:
            uv[: len(uv) // 2] = np.nan
        views.append(uv)
    cal = cb.from_corners([views], [(480, 640)], SPEC.corners, obj, ["opencv"], single=True)
    assert cal.rms < 1e-6
    assert np.isfinite(cal.view_rms).all()
    assert abs(cal.camera.fx - CAM.fx) < 1e-4
    assert abs(cal.camera.coefficients[0] - CAM.coefficients[0]) < 1e-6
    assert all(np.isfinite(v) for v in cal.std.values())


@pytest.fixture(scope="module")
def shots() -> tuple[list[np.ndarray], list[np.ndarray]]:
    return boards.charuco_views(CAM, SPEC, 9, seed=2)


@pytest.mark.slow
def test_find_board_names_the_corners(shots: tuple[list[np.ndarray], list[np.ndarray]]) -> None:
    imgs, gt = shots
    found = find_board(np.stack(imgs), SPEC, device="cpu")
    partial = 0
    for k, (c, g) in enumerate(zip(found, gt, strict=True)):
        assert c is not None, k
        seen = np.isfinite(c[:, 0])
        inside = ((g >= 4) & (g <= np.array([CAM.width, CAM.height]) - 5)).all(1)
        partial += int(not inside.all())
        assert not (seen & ~inside).any(), k  # nothing outside the photo
        assert seen.sum() >= 0.9 * inside.sum(), (k, seen.sum(), inside.sum())
        err = np.linalg.norm(c[seen] - g[seen], axis=1)
        assert err.max() < 0.3, (k, err.max())  # every found corner has the right id
        assert np.median(err) < 0.08, k
    assert partial >= 2  # the views partly outside the photo are found too
    blank = np.full((2, 480, 640), 200, np.uint8)
    assert find_board(blank, SPEC, device="cpu") == [None, None]
    other = Charuco((8, 6), 0.03, 0.022, "5x5_50")  # the wrong dictionary: no marker decodes
    assert find_board(imgs[0], other, device="cpu") == [None]


@pytest.mark.slow
def test_calibrate_board_and_cli_with_charuco(
    shots: tuple[list[np.ndarray], list[np.ndarray]], tmp_path: pytest.TempPathFactory, capsys: pytest.CaptureFixture
) -> None:
    imgs, gt = shots
    cal = calibrate_board(np.stack(imgs), SPEC, model="opencv", device="cpu")
    assert cal.used.all()
    assert cal.rms < 0.1
    mean, worst = boards.camera_error(
        CAM, cal.camera, [g[np.isfinite(c[:, 0])] for c, g in zip(cal.corners, gt, strict=True)]
    )
    assert mean < 0.1, (mean, worst)
    folder = tmp_path / "views"  # type: ignore[operator]
    folder.mkdir()
    for i, img in enumerate(imgs):
        Image.fromarray(img).save(folder / f"{i:02d}.png")
    out = tmp_path / "cam.yaml"  # type: ignore[operator]
    args = ["calibrate", str(folder), "--board", "8x6", "--square", "0.03", "--charuco", "0.022"]
    assert main([*args, "--dictionary", "4x4_50", "--device", "cpu", "-o", str(out)]) == 0
    assert "9/9 views" in capsys.readouterr().out


def test_dictionary_names() -> None:
    assert ch._codes("4x4_50").shape[0] == 50
    assert np.array_equal(ch._codes("DICT_4X4_100")[:50], ch._codes("4x4_50"))
    with pytest.raises(InputError, match="dictionary"):
        ch._codes("9x9_50")
