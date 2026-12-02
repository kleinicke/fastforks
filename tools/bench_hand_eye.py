# ruff: noqa: E501, PLC0415, PLR2004
"""Benchmark hand-eye calibration: fastforks `calibration.hand_eye` vs OpenCV `calibrateHandEye` / `calibrateRobotWorldHandEye`.

    ../ref-venvs/opencv4/bin/python tools/bench_hand_eye.py make   --cases C.npz   # cases + OpenCV 4.11 (numpy, cv2)
    ../fastforks/.venv/bin/python   tools/bench_hand_eye.py ours   --cases C.npz   # ours (torch)
    python                          tools/bench_hand_eye.py report --cases C.npz --out F.jsonl

Synthetic only (no real robot data in `data/`): a 8 x 6 inner-corner board (40 mm squares), a 1280 x 960 camera with
f = 900 px, 0.2 m to 0.9 m from the board, tilts up to 40 deg. Eye-in-hand (camera on the gripper, board fixed) and
eye-to-hand (camera fixed, board on the gripper). The robot poses carry noise (0.05 deg, 0.2 mm), the corners carry
Gaussian pixel noise, the board poses come from `cv2.solvePnP` (IPPE + LM refinement) on the noisy corners, the way a user
gets them. Every method sees the same noisy poses; ours with `corners` additionally sees the corners. Errors are rotation
(deg) and translation (mm) of `X` against the truth; medians and 90th percentiles over the trials. Time is the median
wall clock per call on one CPU thread after a warm-up.
The OpenCV in the fastforks venv (5.0) has no `calibrateHandEye`, so the reference is OpenCV 4.11 (Apache-2.0) in
`ref-venvs/opencv4`.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np

COLS, ROWS, SQUARE = 8, 6, 0.04
K = np.array([[900.0, 0, 640], [0, 900.0, 480], [0, 0, 1]])
SIZE = (1280, 960)
OBJ = np.array([[c * SQUARE, r * SQUARE, 0.0] for r in range(ROWS) for c in range(COLS)])
OBJ -= OBJ.mean(0)


def rot(w: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.Rodrigues(np.asarray(w, dtype=float))[0]


def pose(r: np.ndarray, t: np.ndarray) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = r, t
    return m


def look_at(rng: np.random.Generator, n: int, near: float, far: float) -> list[np.ndarray]:
    """`n` poses board -> camera: the board in front of the camera, tilted, always (mostly) in view."""
    out = []
    while len(out) < n:
        z = rng.uniform(near, far)
        lim = 0.35 * z * 640 / 900
        t = np.array([rng.uniform(-lim, lim), rng.uniform(-lim * 0.75, lim * 0.75), z])
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        r = rot(axis * np.deg2rad(rng.uniform(0, 40))) @ rot([np.pi, 0, 0]) @ rot([0, 0, rng.uniform(0, 2 * np.pi)])
        # the board faces the camera: its z axis points to the camera (r[:, 2] . t < 0 after the flip above)
        b = pose(r, t)
        cam = b[:3, :3] @ OBJ.T + b[:3, 3:]
        uv = K @ cam
        uv = (uv[:2] / uv[2]).T
        if (
            (cam[2] > 0.05).all()
            and (uv > 5).all()
            and (uv[:, 0] < SIZE[0] - 5).all()
            and (uv[:, 1] < SIZE[1] - 5).all()
            and b[:3, 2] @ (-b[:3, 3]) > 0.2 * np.linalg.norm(b[:3, 3])
        ):
            out.append(b)
    return out


def noisy_rt(rng: np.random.Generator, m: np.ndarray, rot_deg: float, t_m: float) -> np.ndarray:
    return pose(
        rot(rng.normal(size=3) * np.deg2rad(rot_deg) / np.sqrt(3)) @ m[:3, :3], m[:3, 3] + rng.normal(size=3) * t_m
    )


def trial(rng: np.random.Generator, n: int, sigma: float, mode: str) -> dict:
    import cv2

    x = pose(rot(rng.normal(size=3) * 0.4), rng.normal(size=3) * 0.06)  # camera -> gripper (or -> base)
    y = pose(rot(rng.normal(size=3) * 0.5), rng.normal(size=3) * 0.4)  # board -> base (or -> gripper)
    boards = look_at(rng, n, 0.25, 0.9)  # true board -> camera
    if mode == "eye_in_hand":
        # Y = G X B  ->  G = Y B^-1 X^-1
        g_true = [y @ np.linalg.inv(b) @ np.linalg.inv(x) for b in boards]
    else:
        # X B = G Y  ->  G = X B Y^-1 (gripper -> base)
        g_true = [x @ b @ np.linalg.inv(y) for b in boards]
    corners, poses = [], []
    for b in boards:
        cam = b[:3, :3] @ OBJ.T + b[:3, 3:]
        uv = K @ cam
        uv = (uv[:2] / uv[2]).T + rng.normal(size=(len(OBJ), 2)) * sigma
        corners.append(uv)
        _ok, rv, tv = cv2.solvePnP(OBJ, uv, K, None, flags=cv2.SOLVEPNP_IPPE)
        rv, tv = cv2.solvePnPRefineLM(OBJ, uv, K, None, rv, tv)
        poses.append(pose(cv2.Rodrigues(rv)[0], tv[:, 0]))
    g_meas = [noisy_rt(rng, g, 0.05, 2e-4) for g in g_true]
    return {"x": x, "y": y, "g": np.stack(g_meas), "b": np.stack(poses), "corners": np.stack(corners)}


def err(est: np.ndarray, true: np.ndarray) -> tuple[float, float]:
    d = est[:3, :3].T @ true[:3, :3]
    ang = np.degrees(np.arccos(np.clip((np.trace(d) - 1) / 2, -1, 1)))
    return float(ang), float(np.linalg.norm(est[:3, 3] - true[:3, 3]) * 1000)


def cv_methods(case: dict, mode: str, only: str | None = None) -> dict[str, np.ndarray]:
    import cv2

    g = case["g"] if mode == "eye_in_hand" else np.linalg.inv(case["g"])  # eye-to-hand: base -> gripper
    b = case["b"]
    args = ([m[:3, :3] for m in g], [m[:3, 3:] for m in g], [m[:3, :3] for m in b], [m[:3, 3:] for m in b])
    out = {}
    for name in ("TSAI", "PARK", "HORAUD", "ANDREFF", "DANIILIDIS"):
        if only not in (None, f"opencv {name.lower()}"):
            continue
        r, t = cv2.calibrateHandEye(*args, method=getattr(cv2, f"CALIB_HAND_EYE_{name}"))
        out[f"opencv {name.lower()}"] = pose(r, t[:, 0])
    # robot-world-hand-eye: cam_T_board = cam_T_gripper' * gripper'_T_base' * base'_T_board
    gi = case["g"] if mode == "eye_to_hand" else np.linalg.inv(case["g"])
    w = ([m[:3, :3] for m in b], [m[:3, 3:] for m in b], [m[:3, :3] for m in gi], [m[:3, 3:] for m in gi])
    for name in ("SHAH", "LI"):
        if only not in (None, f"opencv robot-world {name.lower()}"):
            continue
        _rbw, _tbw, rgc, tgc = cv2.calibrateRobotWorldHandEye(
            *w, method=getattr(cv2, f"CALIB_ROBOT_WORLD_HAND_EYE_{name}")
        )[:4]
        # gripper' -> cam; eye-in-hand: gripper' = gripper, X = cam -> gripper = inverse.  eye-to-hand: gripper' = base.
        out[f"opencv robot-world {name.lower()}"] = np.linalg.inv(pose(rgc, tgc[:, 0]))
    return out


GRID = [(mode, n, s) for mode in ("eye_in_hand", "eye_to_hand") for n in (8, 15, 30) for s in (0.2, 0.5, 1.0)]

if os.environ.get("HE_QUICK"):
    GRID, TRIALS = GRID[:1] + GRID[10:11], 8
else:
    TRIALS = 100


def make(path: Path) -> None:
    import cv2

    cv2.setNumThreads(1)
    data: dict[str, np.ndarray] = {}
    for mode, n, s in GRID:
        rng = np.random.default_rng(n * 100 + int(s * 10) + (7 if mode == "eye_to_hand" else 0))
        cases = [trial(rng, n, s, mode) for _ in range(TRIALS)]
        key = f"{mode}|{n}|{s}"
        for f in ("x", "y", "g", "b", "corners"):
            data[f"{key}|{f}"] = np.stack([c[f] for c in cases])
        refs = {}
        for c in cases:
            for name, m in cv_methods(c, mode).items():
                refs.setdefault(name, []).append(m)
        c = cases[0]
        for name in refs:  # time every method alone
            ts = []
            for _ in range(20):
                t0 = time.perf_counter()
                cv_methods(c, mode, name)
                ts.append(time.perf_counter() - t0)
            data[f"{key}|ref_ms|{name}"] = np.array(statistics.median(ts) * 1000)
        for name, m in refs.items():
            data[f"{key}|ref|{name}"] = np.stack(m)
        print(key, "opencv done", flush=True)
    np.savez(path, **data)


def ours(path: Path) -> None:
    import torch

    from fastforks import calibration

    torch.set_num_threads(1)
    data = dict(np.load(path))
    obj, kk = torch.tensor(OBJ), torch.tensor(K)
    for mode, n, s in GRID:
        key = f"{mode}|{n}|{s}"
        for name, kw in (
            ("ours closed form", {"refine": "none"}),
            ("ours pose refined", {"refine": "pose"}),
            ("ours reprojection", {"refine": "reprojection"}),
        ):
            res, ts = [], []
            for i in range(TRIALS):
                g, b = torch.tensor(data[f"{key}|g"][i]), torch.tensor(data[f"{key}|b"][i])
                opts = kw
                if "reprojection" in name:
                    opts = {
                        "refine": "reprojection",
                        "object_points": obj,
                        "image_points": torch.tensor(data[f"{key}|corners"][i]),
                        "intrinsics": kk,
                    }
                if i == 0:
                    calibration.hand_eye(g, b, mode=mode, **opts)
                t0 = time.perf_counter()
                res.append(calibration.hand_eye(g, b, mode=mode, **opts).matrix.numpy())
                ts.append(time.perf_counter() - t0)
            data[f"{key}|ours|{name}"] = np.stack(res)
            data[f"{key}|ours_ms|{name}"] = np.array(statistics.median(ts) * 1000)
        print(key, "ours done", flush=True)
    np.savez(path, **data)


def report(path: Path, out: Path) -> None:
    data = np.load(path)
    rows = []
    for mode, n, s in GRID:
        key = f"{mode}|{n}|{s}"
        xs = data[f"{key}|x"]
        for tag in ("ref", "ours"):
            for k in [k for k in data.files if k.startswith(f"{key}|{tag}|")]:
                name = k.split("|", 4)[4]
                e = np.array([err(m, x) for m, x in zip(data[k], xs, strict=True)])
                ms = float(data[f"{key}|{tag}_ms|{name}"])
                rows.append(
                    {
                        "mode": mode,
                        "views": n,
                        "corner_sigma_px": s,
                        "trials": len(xs),
                        "method": name,
                        "rot_med_deg": float(np.median(e[:, 0])),
                        "rot_p90_deg": float(np.percentile(e[:, 0], 90)),
                        "t_med_mm": float(np.median(e[:, 1])),
                        "t_p90_mm": float(np.percentile(e[:, 1], 90)),
                        "ms": ms,
                    }
                )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    for r in rows:
        print(
            r["mode"],
            r["views"],
            r["corner_sigma_px"],
            f"{r['method']:<28} rot {r['rot_med_deg']:.3f}/{r['rot_p90_deg']:.3f} t {r['t_med_mm']:.2f}/{r['t_p90_mm']:.2f} mm  {r['ms']}",
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("make", "ours", "report"))
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    {"make": lambda: make(a.cases), "ours": lambda: ours(a.cases), "report": lambda: report(a.cases, a.out)}[a.phase]()


if __name__ == "__main__":
    main()
