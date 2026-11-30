# ruff: noqa: E501, PLR2004
"""Bundle adjustment benchmark: fastforks `matching.bundle_adjust` (GPU) vs scipy sparse `least_squares` (BSD) and GTSAM (BSD).

No BAL data set is on this machine (BAL files can be passed with --bal); the default is a synthetic BAL-like problem: cameras
on an arc looking at a point cloud, the BAL camera model (angle-axis, translation, focal length, k1, k2), pixel noise,
perturbed initial cameras and points. Same start, same observations, same robust loss for every method.

    python tools/bench_bundle_adjust.py make --cams 49 --points 7776 --out p49.npz
    python tools/bench_bundle_adjust.py ours p49.npz            # fastforks venv, GPU under the low GPU-lock tier
    python tools/bench_bundle_adjust.py scipy p49.npz           # a venv with scipy
    python tools/bench_bundle_adjust.py gtsam p49.npz           # ref-venvs/ba (pip gtsam)

Each method prints `method rmse_before rmse_after seconds iterations` (rmse: root mean square pixel distance over the
observations, computed here in numpy for all methods).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np


def rodrigues(w: np.ndarray) -> np.ndarray:
    t = np.linalg.norm(w)
    if t < 1e-12:
        return np.eye(3)
    k = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]) / t
    return np.eye(3) + np.sin(t) * k + (1 - np.cos(t)) * k @ k


def project(cam: np.ndarray, pt: np.ndarray) -> np.ndarray:
    """Vectorised BAL model on cam [M, 9] and pt [M, 3] (rotvec rotation by Rodrigues, x/z)."""
    w = cam[:, :3]
    t = np.linalg.norm(w, axis=1, keepdims=True)
    ts = np.where(t < 1e-12, 1.0, t)
    k = w / ts
    x = pt * np.cos(t) + np.cross(k, pt) * np.sin(t) + k * (k * pt).sum(1, keepdims=True) * (1 - np.cos(t))
    x = x + cam[:, 3:6]
    xy = x[:, :2] / x[:, 2:3]
    r2 = (xy * xy).sum(1, keepdims=True)
    return cam[:, 6:7] * (1 + cam[:, 7:8] * r2 + cam[:, 8:9] * r2 * r2) * xy


def rmse(d: dict, cams: np.ndarray, pts: np.ndarray) -> float:
    r = project(cams[d["ci"]], pts[d["pi"]]) - d["obs"]
    return float(np.sqrt((r * r).sum(1).mean()))


def make(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    c, p = args.cams, args.points
    pts = rng.uniform(-1, 1, (p, 3)) * np.array([4.0, 3.0, 2.0])
    ang = np.linspace(-0.6, 0.6, c) + rng.normal(0, 0.01, c)
    cams = np.zeros((c, 9))
    for i, a in enumerate(ang):
        centre = 14.0 * np.array([np.sin(a), 0.1 * np.sin(3 * a), -np.cos(a)])
        z = -centre / np.linalg.norm(centre)  # looks at the origin
        x = np.cross([0, 1, 0], z)
        x /= np.linalg.norm(x)
        rot = np.stack([x, np.cross(z, x), z])  # rows: camera axes in the world
        cos = (np.trace(rot) - 1) / 2
        th = np.arccos(np.clip(cos, -1, 1))
        axis = np.array([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]]) / (2 * np.sin(th))
        cams[i, :3], cams[i, 3:6] = axis * th, -rot @ centre
        cams[i, 6:] = [1000.0, -0.05, 0.01]
    ci, pi = [], []
    for j in range(p):
        pr = project(cams, np.broadcast_to(pts[j], (c, 3)))
        xc = np.stack([rodrigues(w) @ pts[j] + t for w, t in zip(cams[:, :3], cams[:, 3:6], strict=True)])
        vis = np.flatnonzero((xc[:, 2] > 1) & (np.abs(pr) < 600).all(1))
        if len(vis) < 2:
            continue
        k = min(len(vis), int(rng.integers(3, 9)))
        pick = rng.choice(vis, k, replace=False)
        ci += list(pick)
        pi += [j] * k
    ci, pi = np.array(ci), np.array(pi)
    keep = np.unique(pi)
    remap = -np.ones(p, int)
    remap[keep] = np.arange(len(keep))
    pts, pi = pts[keep], remap[pi]
    obs = project(cams[ci], pts[pi]) + rng.normal(0, args.noise, (len(ci), 2))
    cams0, pts0 = cams.copy(), pts.copy()
    cams0[:, :3] += rng.normal(0, 0.01, (c, 3))
    cams0[:, 3:6] += rng.normal(0, 0.1, (c, 3))
    cams0[:, 6] *= 1 + rng.normal(0, 0.01, c)
    cams0[:, 7:] = [0.0, 0.0]
    pts0 += rng.normal(0, 0.1, pts.shape)
    np.savez_compressed(args.out, cams0=cams0, pts0=pts0, ci=ci, pi=pi, obs=obs, cams_true=cams, pts_true=pts)
    print(f"{args.out}: {c} cameras, {len(pts)} points, {len(ci)} observations")


def load(path: Path) -> dict:
    return dict(np.load(path))


def ours(args: argparse.Namespace) -> None:
    import torch  # noqa: PLC0415

    from fastforks import matching  # noqa: PLC0415

    d = load(args.problem)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    a = (
        torch.tensor(d["cams0"]),
        torch.tensor(d["pts0"]),
        torch.tensor(d["ci"]),
        torch.tensor(d["pi"]),
        torch.tensor(d["obs"]),
    )
    kw = {"iterations": args.iterations, "device": dev, "loss_scale": args.delta}
    matching.bundle_adjust(*a, **kw)  # warm-up (kernels, allocator)
    runs = []
    for _ in range(args.runs):
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        ba = matching.bundle_adjust(*a, **kw)
        runs.append((time.perf_counter() - t, ba))
    runs.sort(key=lambda r: r[0])
    sec, ba = runs[len(runs) // 2]
    peak = torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else 0.0
    print(
        f"ours {rmse(d, d['cams0'], d['pts0']):.4f} {rmse(d, ba.cameras.numpy(), ba.points.numpy()):.4f} {sec:.3f} {ba.iterations} peak_mb={peak:.0f} (fastforks rmse {ba.rmse:.4f})"
    )


def scipy_ba(args: argparse.Namespace) -> None:
    from scipy.optimize import least_squares  # noqa: PLC0415
    from scipy.sparse import lil_matrix  # noqa: PLC0415

    d = load(args.problem)
    c, p, m = len(d["cams0"]), len(d["pts0"]), len(d["ci"])

    def fun(x: np.ndarray) -> np.ndarray:
        return (project(x[: 9 * c].reshape(c, 9)[d["ci"]], x[9 * c :].reshape(p, 3)[d["pi"]]) - d["obs"]).ravel()

    a = lil_matrix((2 * m, 9 * c + 3 * p), dtype=int)
    i = np.arange(m)
    for s in range(2):
        for k in range(9):
            a[2 * i + s, d["ci"] * 9 + k] = 1
        for k in range(3):
            a[2 * i + s, 9 * c + d["pi"] * 3 + k] = 1
    x0 = np.concatenate([d["cams0"].ravel(), d["pts0"].ravel()])
    t = time.perf_counter()
    res = least_squares(
        fun,
        x0,
        jac_sparsity=a,
        verbose=0,
        x_scale="jac",
        ftol=1e-10,
        xtol=1e-12,
        gtol=1e-12,
        method="trf",
        loss="huber",
        f_scale=args.delta,
        max_nfev=args.iterations,
    )
    sec = time.perf_counter() - t
    print(
        f"scipy {rmse(d, d['cams0'], d['pts0']):.4f} {rmse(d, res.x[: 9 * c].reshape(c, 9), res.x[9 * c :].reshape(p, 3)):.4f} {sec:.3f} {res.nfev}"
    )


def gtsam_ba(args: argparse.Namespace) -> None:
    import gtsam  # noqa: PLC0415  # ty: ignore[unresolved-import]

    d = load(args.problem)
    c, p = len(d["cams0"]), len(d["pts0"])
    g = gtsam.NonlinearFactorGraph()
    noise = gtsam.noiseModel.Robust.Create(
        gtsam.noiseModel.mEstimator.Huber.Create(args.delta), gtsam.noiseModel.Isotropic.Sigma(2, 1.0)
    )
    init = gtsam.Values()
    for i in range(c):
        w = d["cams0"][i, :3]
        pose = gtsam.Pose3(gtsam.Rot3(rodrigues(w)), d["cams0"][i, 3:6]).inverse()  # camera -> world
        cal = gtsam.Cal3Bundler(*d["cams0"][i, 6:], 0.0, 0.0)
        init.insert(gtsam.symbol("c", i), gtsam.PinholeCameraCal3Bundler(pose, cal))
    for j in range(p):
        init.insert(gtsam.symbol("p", j), d["pts0"][j])
    for k in range(len(d["ci"])):
        g.add(
            gtsam.GeneralSFMFactorCal3Bundler(
                d["obs"][k], noise, gtsam.symbol("c", int(d["ci"][k])), gtsam.symbol("p", int(d["pi"][k]))
            )
        )
    prm = gtsam.LevenbergMarquardtParams()
    prm.setMaxIterations(args.iterations)
    prm.setRelativeErrorTol(1e-8)
    prm.setLinearSolverType("MULTIFRONTAL_CHOLESKY")
    t = time.perf_counter()
    out = gtsam.LevenbergMarquardtOptimizer(g, init, prm)
    res = out.optimize()
    sec = time.perf_counter() - t
    cams = np.zeros((c, 9))
    for i in range(c):
        cam = res.atPinholeCameraCal3Bundler(gtsam.symbol("c", i))
        pose = cam.pose().inverse()
        r = pose.rotation().matrix()
        th = np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))
        axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / (2 * np.sin(th) + 1e-300)
        cal = cam.calibration()
        cams[i] = [*(axis * th), *pose.translation(), cal.fx(), cal.k1(), cal.k2()]
    pts = np.stack([res.atPoint3(gtsam.symbol("p", j)) for j in range(p)])
    print(f"gtsam {rmse(d, d['cams0'], d['pts0']):.4f} {rmse(d, cams, pts):.4f} {sec:.3f} {out.iterations()}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["make", "ours", "scipy", "gtsam"])
    ap.add_argument("problem", nargs="?", type=Path)
    ap.add_argument("--cams", type=int, default=49)
    ap.add_argument("--points", type=int, default=7776)
    ap.add_argument("--noise", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--iterations", type=int, default=50)
    ap.add_argument("--delta", type=float, default=1.0)
    ap.add_argument("--runs", type=int, default=3)
    a = ap.parse_args()
    {"make": make, "ours": ours, "scipy": scipy_ba, "gtsam": gtsam_ba}[a.phase](a)


if __name__ == "__main__":
    main()
