"""Benchmark board calibration: fastforks (`calibration.calibrate_board` / `calibrate_rig`) vs OpenCV.

    uv run python tools/bench_calibration.py accuracy             # synthetic + real accuracy (CPU, no GPU needed)
    uv run python tools/bench_calibration.py charuco              # ChArUco accuracy vs cv2.aruco.CharucoDetector
    uv run python tools/bench_calibration.py speed --device cpu   # detection / solve speed and peak memory
    uv run python tools/bench_calibration.py speed --device cuda  # (under a GPU lock)

Detectors: fastforks `find_board`, `cv2.findChessboardCorners` (adaptive threshold + normalise) + `cornerSubPix`
(11 x 11, the OpenCV tutorial) and `cv2.findChessboardCornersSB` (exhaustive + accuracy). Solvers: fastforks LM and
`cv2.calibrateCamera` / `cv2.fisheye.calibrate` / `cv2.stereoCalibrate`, each on every detector's corners.

Synthetic (`tests/boards.py`): a distorted pinhole camera (`k1 = -0.32`) and a KB4 fisheye, 1280 x 960, 9 x 6
board, 20 random views per seed, 3 seeds; supersampled, blurred (sigma 0.6), noise 1 %, uint8. Metrics: corner error
vs the exact corners, detection rate, the order (corner 0 at the dark corner), and the camera error = mean / max
pixel distance between the true and the estimated camera's projection of the same rays (after the best rotation)
inside the radius of the observed corners (`boards.camera_error`).
Real: the OpenCV stereo samples (`left/rightNN.jpg`, 640 x 480, 13 pairs): 2-fold hold-out (calibrate on the even /
odd photos, PnP + RMS on the others, on the SB corners as a neutral reference) and the rectified epipolar error of
the held-out pairs (`cv2.stereoRectify` + `undistortPoints` with each estimate: mean |y_l - y_r|).
ChArUco (`tests/boards.py` `charuco_views`): the same distorted pinhole camera, an 11 x 8 board (30 mm squares, 22 mm
`5x5_100` markers), 6 seeds x 15 views, every third view shifted so part of the board leaves the photo. fastforks
`find_board` vs `cv2.aruco.CharucoDetector.detectBoard` (default parameters, its own sub-pixel refinement): corners
found, wrong ids (> 3 px off), corner error, and the camera error of each solver on each detector's corners.
Speed: median of 5 runs after warm-up over all images of one set; peak RSS above the process baseline (CPU) or
`max_memory_allocated` / `reserved` (GPU), each method in its own process.
"""

from __future__ import annotations

import argparse
import json
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import boards
from fastforks.calibration import Charuco
from fastforks.calibration import board as cb
from fastforks.stereo.geometry.cameras import Camera, camera

BOARD = (9, 6)
SQUARE = 0.025
REAL = Path("/home/florian/projects/data/calibration/opencv_samples_stereo")
CACHE = Path(tempfile.gettempdir()) / "fastforks_bench_calibration"
CAMS = {
    "opencv": camera("pinhole-opencv", 1280, 960, 880, 875, 645, 478, -0.32, 0.13, 0.0008, -0.0006, -0.025),
    "kb4": camera("kb4", 1280, 960, 480, 480, 642, 481, 0.025, -0.006, 0.0015, -0.0004),
}
SEEDS = (11, 12, 13)
N_VIEWS = 20
CHARUCO = Charuco((11, 8), 0.03, 0.022, "5x5_100")
CHARUCO_SEEDS = (3, 4, 5, 6, 7, 8)
CRIT = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)


def synthetic(name: str, seed: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    path = CACHE / f"{name}_{seed}.npz"
    if path.exists():
        z = np.load(path)
        return list(z["imgs"]), list(z["gt"])
    imgs, gt, _ = boards.views(CAMS[name], BOARD, SQUARE, N_VIEWS, seed)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, imgs=np.stack(imgs), gt=np.stack(gt))
    return imgs, gt


def real(side: str) -> list[np.ndarray]:
    files = sorted(REAL.glob(f"{side}*.jpg"))
    return [cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) for f in files]


def charuco_synthetic(seed: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    path = CACHE / f"charuco_{seed}.npz"
    if path.exists():
        z = np.load(path)
        return list(z["imgs"]), list(z["gt"])
    imgs, gt = boards.charuco_views(CAMS["opencv"], CHARUCO, 15, seed)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, imgs=np.stack(imgs), gt=np.stack(gt))
    return imgs, gt


# --- detectors: per image [54, 2] float64 or None


def det_ours(imgs: list[np.ndarray], device: str = "cpu") -> list[np.ndarray | None]:
    return cb.find_board(imgs, BOARD, device=device)


def det_cv(imgs: list[np.ndarray]) -> list[np.ndarray | None]:
    out: list[np.ndarray | None] = []
    for img in imgs:
        ok, c = cv2.findChessboardCorners(img, BOARD, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if ok:
            c = cv2.cornerSubPix(img, c, (11, 11), (-1, -1), CRIT)
        out.append(c.reshape(-1, 2).astype(np.float64) if ok else None)
    return out


def det_sb(imgs: list[np.ndarray]) -> list[np.ndarray | None]:
    out: list[np.ndarray | None] = []
    for img in imgs:
        ok, c = cv2.findChessboardCornersSB(img, BOARD, cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
        out.append(c.reshape(-1, 2).astype(np.float64) if ok else None)
    return out


def det_charuco_ours(imgs: list[np.ndarray], device: str = "cpu") -> list[np.ndarray | None]:
    return cb.find_board(imgs, CHARUCO, device=device)


def det_charuco_cv(imgs: list[np.ndarray]) -> list[np.ndarray | None]:
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    det = cv2.aruco.CharucoDetector(cv2.aruco.CharucoBoard(CHARUCO.squares, CHARUCO.square, CHARUCO.marker, d))
    out: list[np.ndarray | None] = []
    for img in imgs:
        cc, ids, _, _ = det.detectBoard(img)
        if ids is None or len(ids) < 8:  # noqa: PLR2004 - as find_board: too few to constrain a pose
            out.append(None)
            continue
        a = np.full((len(CHARUCO.object_points()), 2), np.nan)
        a[ids.ravel()] = cc.reshape(-1, 2)
        out.append(a)
    return out


DETECTORS = {"fastforks": det_ours, "cv2-classic": det_cv, "cv2-SB": det_sb}


def align(found: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, bool]:
    """`found` in the order of `ref` (identity or 180 degrees) and whether it already was."""
    rev = found.reshape(BOARD[1], BOARD[0], 2)[::-1, ::-1].reshape(-1, 2)
    same = np.linalg.norm(found - ref, axis=1).mean() <= np.linalg.norm(rev - ref, axis=1).mean()
    return (found if same else rev), bool(same)


# --- solvers


def obj() -> np.ndarray:
    return boards.object_points(BOARD, SQUARE).astype(np.float32)


def cam_from_cv(model: str, k: np.ndarray, d: np.ndarray, size: tuple[int, int]) -> Camera:
    h, w = size
    coef = list(np.ravel(d))
    cid = "kb4" if model == "kb4" else ("pinhole" if model == "pinhole" else "pinhole-opencv")
    coef = coef[:4] if model in ("kb4", "radtan") else (coef[:5] if model == "opencv" else [])
    return camera(cid, w, h, k[0, 0], k[1, 1], k[0, 2], k[1, 2], *coef)


def solve_cv(model: str, corners: list[np.ndarray], size: tuple[int, int]) -> tuple[Camera, float, float]:
    """`(camera, rms, seconds)` of `cv2.calibrateCamera` / `cv2.fisheye.calibrate`."""
    h, w = size
    o = [obj()] * len(corners)
    pts = [c.astype(np.float32).reshape(-1, 1, 2) for c in corners]
    t0 = time.perf_counter()
    if model == "kb4":
        flags = cv2.CALIB_RECOMPUTE_EXTRINSIC | cv2.CALIB_FIX_SKEW  # OpenCV 5: shared CALIB_ flags
        rms, k, d, _, _ = cv2.fisheye.calibrate(
            [x.reshape(1, -1, 3) for x in o], [c.astype(np.float64).reshape(1, -1, 2) for c in corners],
            (w, h), None, None, flags=flags,  # OpenCV 5 fisheye: float64 [1, N, C] only
            criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-10),
        )  # fmt: skip
    else:
        flags = {"opencv": 0, "radtan": cv2.CALIB_FIX_K3, "pinhole": cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2
                 | cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST}[model]  # fmt: skip
        rms, k, d, _, _ = cv2.calibrateCamera(o, pts, (w, h), None, None, flags=flags)
    return cam_from_cv(model, k, d, size), float(rms), time.perf_counter() - t0


def solve_ours(model: str, corners: list[np.ndarray], size: tuple[int, int]) -> tuple[Camera, float, float]:
    t0 = time.perf_counter()
    import warnings  # noqa: PLC0415

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # outlier views: counted in `used`
        cal = cb.from_corners([list(corners)], [size], BOARD, boards.object_points(BOARD, SQUARE), [model], single=True)
    assert isinstance(cal, cb.BoardCalibration)  # noqa: S101 - single=True
    return cal.camera, cal.rms, time.perf_counter() - t0


# --- accuracy


def acc_synthetic() -> list[dict]:
    rows = []
    for name, cam in CAMS.items():
        models = ("opencv", "radtan") if name == "opencv" else ("kb4",)
        for seed in SEEDS:
            imgs, gt = synthetic(name, seed)
            dets = {k: f(imgs) for k, f in DETECTORS.items()}
            for k, found in dets.items():
                errs, order = [], []
                for f, g in zip(found, gt, strict=True):
                    if f is None:
                        continue
                    a, same = align(f, g)
                    errs.append(np.linalg.norm(a - g, axis=1))
                    order.append(same)
                e = np.concatenate(errs) if errs else np.array([np.nan])
                rows.append({"part": "synthetic-detect", "camera": name, "seed": seed, "detector": k,
                             "found": len(errs), "of": len(imgs), "order_ok": int(sum(order)),
                             "corner_mean": float(e.mean()), "corner_p95": float(np.quantile(e, 0.95))})  # fmt: skip
            for k, found in dets.items():
                pairs = [(align(f, g)[0], g) for f, g in zip(found, gt, strict=True) if f is not None]
                if len(pairs) < 3:  # noqa: PLR2004
                    continue
                cs = [p[0] for p in pairs]
                for model in models:
                    for sname, solve in (("fastforks", solve_ours), ("cv2", solve_cv)):
                        est, rms, sec = solve(model, cs, (cam.height, cam.width))
                        mean, mx = boards.camera_error(cam, est, gt, step=16)
                        rows.append({"part": "synthetic-calib", "camera": name, "seed": seed, "detector": k,
                                     "solver": sname, "model": model, "rms": rms, "cam_err_mean": mean,
                                     "cam_err_max": mx, "fx_err_pct": 100 * (est.fx / cam.fx - 1),
                                     "pp_err": float(np.hypot(est.cx - cam.cx, est.cy - cam.cy)),
                                     "solve_s": sec})  # fmt: skip
    return rows


def _pnp_rms(cam: Camera, model: str, corners: list[np.ndarray]) -> float:
    k = np.array([[cam.fx, 0, cam.cx], [0, cam.fy, cam.cy], [0, 0, 1]])
    d = np.array(cam.coefficients[:4] if model in ("kb4", "radtan") else cam.coefficients[:5])
    e2 = []
    for c in corners:
        if model == "kb4":
            und = cv2.fisheye.undistortPoints(c.reshape(-1, 1, 2), k, d)
            _, rv, tv = cv2.solvePnP(obj(), und, np.eye(3), None)
            p, _ = cv2.fisheye.projectPoints(obj().reshape(-1, 1, 3), rv, tv, k, d)
        else:
            _, rv, tv = cv2.solvePnP(obj(), c, k, d)
            p, _ = cv2.projectPoints(obj(), rv, tv, k, d)
        e2.append(np.square(p.reshape(-1, 2) - c).sum(1))
    return float(np.sqrt(np.concatenate(e2).mean()))


def acc_real() -> list[dict]:  # noqa: C901 - one table
    rows = []
    left, right = real("left"), real("right")
    size = left[0].shape[:2]
    det = {k: (f(left), f(right)) for k, f in DETECTORS.items()}
    for k, (fl, fr) in det.items():
        rows.append({"part": "real-detect", "detector": k, "found_left": sum(c is not None for c in fl),
                     "found_right": sum(c is not None for c in fr), "of": len(left)})  # fmt: skip
    ref_l, ref_r = det["cv2-SB"]
    # orders: fastforks puts corner 0 at the dark corner; OpenCV's order can flip, align to SB per view
    aligned = {}
    for k, (fl, fr) in det.items():
        al = [None if c is None or r is None else align(c, r)[0] for c, r in zip(fl, ref_l, strict=True)]
        ar = [None if c is None or r is None else align(c, r)[0] for c, r in zip(fr, ref_r, strict=True)]
        aligned[k] = (al, ar)
    n = len(left)
    for model in ("opencv", "radtan"):
        for k, (al, _) in aligned.items():
            for sname, solve in (("fastforks", solve_ours), ("cv2", solve_cv)):
                held = []
                for fold in (0, 1):
                    train = [al[i] for i in range(n) if i % 2 == fold and al[i] is not None]
                    test = [ref_l[i] for i in range(n) if i % 2 != fold and ref_l[i] is not None]
                    est, _, _ = solve(model, train, size)
                    held.append(_pnp_rms(est, model, test))
                rows.append({"part": "real-holdout", "model": model, "detector": k, "solver": sname,
                             "holdout_rms": float(np.mean(held))})  # fmt: skip
    # stereo: fastforks calibrate_rig vs cv2.stereoCalibrate (joint, from calibrateCamera initial values)
    for k, (al, ar) in aligned.items():
        for sname in ("fastforks", "cv2"):
            dy = []
            for fold in (0, 1):
                idx = [i for i in range(n) if i % 2 == fold and al[i] is not None and ar[i] is not None]
                test = [i for i in range(n) if i % 2 != fold and ref_l[i] is not None and ref_r[i] is not None]
                if sname == "fastforks":
                    pts = boards.object_points(BOARD, SQUARE)
                    rig = cb.from_corners([[al[i] for i in idx], [ar[i] for i in idx]], [size, size], BOARD, pts,
                                          ["radtan", "radtan"], single=False)  # fmt: skip
                    assert isinstance(rig, cb.RigCalibration)  # noqa: S101 - single=False
                    st = rig.stereo()
                    kk = [np.array([[c.fx, 0, c.cx], [0, c.fy, c.cy], [0, 0, 1]]) for c in (st.left, st.right)]
                    dd = [np.array(c.coefficients[:5]) for c in (st.left, st.right)]
                    r, t = st.R, st.T
                else:
                    o = [obj()] * len(idx)
                    pl = [al[i].astype(np.float32) for i in idx]
                    pr = [ar[i].astype(np.float32) for i in idx]
                    w_h = (size[1], size[0])
                    _, k1, d1, _, _ = cv2.calibrateCamera(o, pl, w_h, None, None, flags=cv2.CALIB_FIX_K3)
                    _, k2, d2, _, _ = cv2.calibrateCamera(o, pr, w_h, None, None, flags=cv2.CALIB_FIX_K3)
                    _, k1, d1, k2, d2, r, t, _, _ = cv2.stereoCalibrate(
                        o, pl, pr, k1, d1, k2, d2, w_h, flags=cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K3,
                        criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-10),
                    )  # fmt: skip
                    kk, dd = [k1, k2], [d1, d2]
                r1, r2, p1, p2, *_ = cv2.stereoRectify(
                    kk[0], dd[0], kk[1], dd[1], (size[1], size[0]), r, np.reshape(t, (3, 1)), alpha=0
                )
                for i in test:
                    ul = cv2.undistortPoints(ref_l[i].reshape(-1, 1, 2), kk[0], dd[0], R=r1, P=p1).reshape(-1, 2)
                    ur = cv2.undistortPoints(ref_r[i].reshape(-1, 1, 2), kk[1], dd[1], R=r2, P=p2).reshape(-1, 2)
                    dy.append(np.abs(ul[:, 1] - ur[:, 1]))
            rows.append({"part": "real-stereo", "detector": k, "solver": sname,
                         "epipolar_dy_mean": float(np.concatenate(dy).mean()),
                         "epipolar_dy_p95": float(np.quantile(np.concatenate(dy), 0.95)),
                         "baseline_squares": float(np.linalg.norm(t)) / SQUARE})  # fmt: skip
    return rows


def acc_charuco() -> list[dict]:
    cam = CAMS["opencv"]
    obj3 = CHARUCO.object_points()
    rows = []
    for seed in CHARUCO_SEEDS:
        imgs, gt = charuco_synthetic(seed)
        dets = {"fastforks": det_charuco_ours(imgs), "cv2-CharucoDetector": det_charuco_cv(imgs)}
        region = [c[np.isfinite(c[:, 0])] for c in dets["cv2-CharucoDetector"] if c is not None]
        inside = sum(int(((g >= 4) & (g <= np.array([cam.width, cam.height]) - 5)).all(1).sum()) for g in gt)  # noqa: PLR2004
        for k, found in dets.items():
            e = np.concatenate([np.linalg.norm(c - g, axis=1) for c, g in zip(found, gt, strict=True) if c is not None])
            e = e[np.isfinite(e)]
            good = e[e <= 3]  # noqa: PLR2004 - a wrong id
            row = {"part": "charuco", "seed": seed, "detector": k, "views": sum(c is not None for c in found),
                   "of": len(imgs), "corners": len(e), "inside": inside, "wrong_ids": int((e > 3).sum()),  # noqa: PLR2004
                   "corner_median": float(np.median(good)), "corner_p95": float(np.quantile(good, 0.95))}  # fmt: skip
            views = [c for c in found if c is not None]
            import warnings  # noqa: PLC0415

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                ours = cb.from_corners(
                    [views], [(cam.height, cam.width)], CHARUCO.corners, obj3, ["opencv"], single=True
                )
            assert isinstance(ours, cb.BoardCalibration)  # noqa: S101 - single=True
            seen = [np.isfinite(c[:, 0]) for c in views]
            _, kk, dd, _, _ = cv2.calibrateCamera([obj3[m].astype(np.float32) for m in seen],
                                                   [c[m].astype(np.float32) for c, m in zip(views, seen, strict=True)],
                                                   (cam.width, cam.height), None, None)  # fmt: skip
            for sname, est in (
                ("fastforks", ours.camera),
                ("cv2", cam_from_cv("opencv", kk, dd, (cam.height, cam.width))),
            ):
                row[f"cam_err_{sname}"] = boards.camera_error(cam, est, region)[0]
            rows.append(row)
            print(json.dumps(row), flush=True)
    return rows


# --- speed (one method per process)


def _rss_mb() -> float:
    status = Path("/proc/self/status").read_text(encoding="ascii").splitlines()
    return next(int(line.split()[1]) for line in status if line.startswith("VmRSS")) / 1024


def speed_one(method: str, data: str, device: str, runs: int) -> dict:  # noqa: C901 - one branch per method
    imgs = {"synthetic": lambda: synthetic("opencv", SEEDS[0])[0], "real": lambda: real("left"),
            "charuco": lambda: charuco_synthetic(CHARUCO_SEEDS[0])[0]}[data]()  # fmt: skip
    size = imgs[0].shape[:2]
    if method.startswith("fastforks-detect") and device == "cuda":
        torch.cuda.init()
    base = _rss_mb()
    if method == "fastforks-detect":

        def run() -> object:
            out = (det_charuco_ours if data == "charuco" else det_ours)(imgs, device)
            if device == "cuda":
                torch.cuda.synchronize()
            return out
    elif method in ("cv2-classic", "cv2-SB", "cv2-charuco"):

        def run() -> object:
            return det_charuco_cv(imgs) if method == "cv2-charuco" else DETECTORS[method](imgs)
    else:  # solvers on the SB corners
        corners = [c for c in det_sb(imgs) if c is not None]
        model = "opencv"
        solve = solve_ours if method == "fastforks-solve" else solve_cv

        def run() -> object:
            return solve(model, corners, size)

    for _ in range(2):
        run()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        run()
        times.append(time.perf_counter() - t0)
    row = {"part": "speed", "method": method, "data": data, "device": device, "images": len(imgs),
           "size": f"{size[1]}x{size[0]}", "median_s": statistics.median(times),
           "per_image_ms": 1000 * statistics.median(times) / len(imgs),
           "threads": torch.get_num_threads(), "cv2_threads": cv2.getNumThreads(),
           "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 - base}  # fmt: skip
    if device == "cuda":
        row["gpu_alloc_mb"] = torch.cuda.max_memory_allocated() / 2**20
        row["gpu_reserved_mb"] = torch.cuda.max_memory_reserved() / 2**20
        row["gpu"] = torch.cuda.get_device_name()
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("part", choices=("accuracy", "charuco", "speed", "_one"))
    ap.add_argument("--sets", default="synthetic,real", help="speed: comma-separated synthetic, real, charuco")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--method", default="")
    ap.add_argument("--data", default="synthetic")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    if a.part == "_one":
        print(json.dumps(speed_one(a.method, a.data, a.device, a.runs)))
        return
    if a.part == "charuco":
        rows = acc_charuco()
    elif a.part == "accuracy":
        rows = []
        for part in (acc_real, acc_synthetic):  # the real data first: it is small
            rows += part()
            if a.out:
                a.out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    else:
        synthetic("opencv", SEEDS[0])  # render once, outside the timed processes
        charuco_synthetic(CHARUCO_SEEDS[0])
        rows = []
        for data in a.sets.split(","):
            methods = ["fastforks-detect"] if a.device == "cuda" else (
                ["fastforks-detect", "cv2-charuco"] if data == "charuco" else
                ["fastforks-detect", "cv2-classic", "cv2-SB", "fastforks-solve", "cv2-solve"])  # fmt: skip
            for m in methods:
                cmd = [sys.executable, __file__, "_one", "--method", m, "--data", data, "--device", a.device,
                       "--runs", str(a.runs)]  # fmt: skip
                rows.append(json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout))
    text = "\n".join(json.dumps(r) for r in rows)
    print(text)
    if a.out:
        a.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
