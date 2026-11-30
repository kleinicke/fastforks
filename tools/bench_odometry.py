# ruff: noqa: E501, TRY003, EM102, PLR2004
"""RGB-D visual odometry on a TUM RGB-D sequence: `matching.visual_odometry` vs OpenCV ORB baselines (ATE RMSE, time).

    # ours (fastforks venv, GPU under the low GPU-lock tier)
    python tools/bench_odometry.py ours --seq SEQ --out ours.npz [--model aliked-lightglue] [--stride 1] [--max N]
    # baselines (a venv with OpenCV 4.x; ref-venvs/opencv4)
    ref-venvs/opencv4/bin/python tools/bench_odometry.py orb --seq SEQ --out orb.npz [--stride 1] [--max N]
    # ATE (numpy only)
    python tools/bench_odometry.py report --seq SEQ --out ours.npz orb.npz

Data: TUM RGB-D freiburg1 sequence (`data/multiview/tum_independent/rgbd_dataset_freiburg1_room`): RGB images undistorted
with the sequence's calibration, depth (16-bit PNG, 5000 per metre) registered to the RGB camera and undistorted
(nearest), frames associated with the ground truth by timestamp (20 ms). Metric: absolute trajectory error (ATE RMSE of
the camera centres after a rigid Umeyama alignment, no scale) and the time of the whole tracking loop per frame
(images already decoded and undistorted; image loading excluded for all methods).

Baselines (OpenCV, Apache-2.0): `orb-pnp` is ORB (1000 features) + brute-force matching + `solvePnPRansac` with the same
depth lookup and keyframe rules as ours; `orb-essential` is consecutive-frame ORB + `findEssentialMat` + `recoverPose`
with the metric scale of every step taken from the depth (median ratio of the depth to the triangulated depth).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

K = np.array([[517.3, 0, 318.6], [0, 516.5, 255.3], [0, 0, 1]])  # freiburg1
DIST = np.array([0.2624, -0.9531, -0.0054, 0.0026, 1.1633])
DEPTH_SCALE = 5000.0
MAX_DEPTH = 5.0


def read_list(path: Path) -> list[tuple[float, str]]:
    return [(float(a), b) for a, b, *_ in (line.split() for line in path.read_text().splitlines() if line[0] != "#")]


def nearest(times: np.ndarray, t: float) -> int:
    return int(np.argmin(np.abs(times - t)))


def quat_pose(q: list[float]) -> np.ndarray:
    tx, ty, tz, qx, qy, qz, qw = q
    r = np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ]
    )
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = r, [tx, ty, tz]
    return m


def load(seq: Path, stride: int, limit: int | None) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """Undistorted RGB (uint8 HWC) and depth (metres, float32) of the associated frames and the GT camera centres."""
    rgb = read_list(seq / "rgb.txt")[::stride][:limit]
    depth = read_list(seq / "depth.txt")
    gt = np.array(
        [
            [float(v) for v in line.split()]
            for line in (seq / "groundtruth.txt").read_text().splitlines()
            if line[0] != "#"
        ]
    )
    dt = np.array([d[0] for d in depth])
    h, w = cv2.imread(str(seq / rgb[0][1])).shape[:2]
    m1, m2 = cv2.initUndistortRectifyMap(K, DIST, None, K, (w, h), cv2.CV_16SC2)
    images, depths, centres = [], [], []
    for t, name in rgb:
        i = nearest(gt[:, 0], t)
        if abs(gt[i, 0] - t) > 0.02:
            raise SystemExit(f"no ground truth within 20 ms of {t}")
        d = cv2.imread(str(seq / depth[nearest(dt, t)][1]), cv2.IMREAD_UNCHANGED).astype(np.float32) / DEPTH_SCALE
        images.append(cv2.remap(cv2.imread(str(seq / name)), m1, m2, cv2.INTER_LINEAR)[..., ::-1].copy())
        depths.append(cv2.remap(d, m1, m2, cv2.INTER_NEAREST))
        centres.append(gt[i, 1:4])
    return images, depths, np.array(centres)


def ate(est: np.ndarray, gt: np.ndarray) -> float:
    """RMSE of the positions `est` [N, 3] against `gt` after a rigid (Umeyama, no scale) alignment."""
    if not np.isfinite(est).all():
        return float("inf")
    mu_e, mu_g = est.mean(0), gt.mean(0)
    u, _, vt = np.linalg.svd((gt - mu_g).T @ (est - mu_e))
    s = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    r = u @ s @ vt
    aligned = (r @ (est - mu_e).T).T + mu_g
    return float(np.sqrt(((aligned - gt) ** 2).sum(1).mean()))


def ours(args: argparse.Namespace) -> None:
    import torch  # noqa: PLC0415

    from fastforks import matching  # noqa: PLC0415

    images, depths, gt = load(args.seq, args.stride, args.max)
    model = matching.load(args.model)
    kk = torch.tensor(K, dtype=torch.float32)
    matching.visual_odometry(model, images[:6], depths[:6], kk)  # warm-up
    torch.cuda.synchronize()
    times = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        traj = matching.visual_odometry(model, images, depths, kk)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    np.savez(
        args.out,
        positions=traj.positions.numpy(),
        gt=gt,
        seconds=np.median(times),
        n=len(images),
        keyframes=int(traj.keyframes.sum()),
        lost=int(traj.lost.sum()),
        peak_mb=torch.cuda.max_memory_allocated() / 2**20,
        reserved_mb=torch.cuda.max_memory_reserved() / 2**20,
    )
    print(f"ours {args.model}: n={len(images)} ate={ate(traj.positions.numpy(), gt):.4f} m, {np.median(times):.2f} s")


def _orb_pair(orb, bf, ga, gb):  # noqa: ANN001, ANN202
    ka, da = orb.detectAndCompute(ga, None)
    kb, db = orb.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return None
    matches = bf.match(da, db)
    return np.float32([ka[m.queryIdx].pt for m in matches]), np.float32([kb[m.trainIdx].pt for m in matches])


def _lift(depth: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ix = np.clip(np.round(p[:, 0]).astype(int), 0, depth.shape[1] - 1)
    iy = np.clip(np.round(p[:, 1]).astype(int), 0, depth.shape[0] - 1)
    z = depth[iy, ix]
    ok = np.isfinite(z) & (z > 0) & (z < MAX_DEPTH)
    x = np.stack([(p[:, 0] - K[0, 2]) / K[0, 0] * z, (p[:, 1] - K[1, 2]) / K[1, 1] * z, z], 1)
    return x, ok


def _inv(m: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = m[:3, :3].T, -m[:3, :3].T @ m[:3, 3]
    return out


def orb_pnp(images: list[np.ndarray], depths: list[np.ndarray]) -> tuple[np.ndarray, int]:
    orb, bf = cv2.ORB_create(1000), cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    grey = [cv2.cvtColor(i, cv2.COLOR_RGB2GRAY) for i in images]
    n = len(images)
    poses = np.tile(np.eye(4), (n, 1, 1))
    ref, vel, nkey = 0, np.eye(4), 1

    def track(r: int, j: int) -> tuple[np.ndarray | None, int]:
        pair = _orb_pair(orb, bf, grey[r], grey[j])
        if pair is None:
            return None, 0
        pa, pb = pair
        x, ok = _lift(depths[r], pa)
        if ok.sum() < 8:
            return None, 0
        found, rv, tv, inl = cv2.solvePnPRansac(
            x[ok].astype(np.float64),
            pb[ok].astype(np.float64),
            K,
            None,
            iterationsCount=500,
            reprojectionError=2.0,
            flags=cv2.SOLVEPNP_AP3P,
        )
        if not found or inl is None or len(inl) < 8:
            return None, 0
        t = np.eye(4)
        t[:3, :3], t[:3, 3] = cv2.Rodrigues(rv)[0], tv[:, 0]
        return t, len(inl)

    for j in range(1, n):
        rel, c = track(ref, j)
        far = rel is not None and (
            np.linalg.norm(rel[:3, 3]) > 0.25 or np.arccos(np.clip((np.trace(rel[:3, :3]) - 1) / 2, -1, 1)) > 0.4
        )
        if (rel is None or c < 60 or far) and ref != j - 1:
            ref = j - 1
            nkey += 1
            rel, c = track(ref, j)
        if rel is None or not np.isfinite(rel).all():
            poses[j] = poses[j - 1] @ vel
            continue
        poses[j] = poses[ref] @ _inv(rel)
    return poses[:, :3, 3], nkey


def orb_essential(images: list[np.ndarray], depths: list[np.ndarray]) -> tuple[np.ndarray, int]:
    orb, bf = cv2.ORB_create(1000), cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    grey = [cv2.cvtColor(i, cv2.COLOR_RGB2GRAY) for i in images]
    n = len(images)
    poses = np.tile(np.eye(4), (n, 1, 1))
    for j in range(1, n):
        pair = _orb_pair(orb, bf, grey[j - 1], grey[j])
        rel = None
        if pair is not None and len(pair[0]) >= 8:
            pa, pb = pair
            e, mask = cv2.findEssentialMat(pa, pb, K, cv2.RANSAC, 0.999, 1.0)
            if e is not None and e.shape == (3, 3):
                _, r, t, mask = cv2.recoverPose(e, pa, pb, K, mask=mask)
                keep = mask.ravel() > 0
                x, ok = _lift(depths[j - 1], pa)
                sel = keep & ok
                if sel.sum() >= 8:
                    p0 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
                    p1 = K @ np.hstack([r, t])
                    xh = cv2.triangulatePoints(p0, p1, pa[sel].T.astype(np.float64), pb[sel].T.astype(np.float64))
                    zt = xh[2] / xh[3]
                    good = zt > 0
                    if good.sum() >= 8:
                        s = np.median(x[sel][good, 2] / zt[good])
                        rel = np.eye(4)
                        rel[:3, :3], rel[:3, 3] = r, (t * s)[:, 0]
                        if not np.isfinite(rel).all() or np.linalg.norm(rel[:3, 3]) > 1.0:
                            rel = None  # an implausible step (more than 1 m between frames)
        if rel is None or not np.isfinite(rel).all():
            poses[j] = poses[j - 1]  # lost: hold the pose
            continue
        poses[j] = poses[j - 1] @ _inv(rel)
    return poses[:, :3, 3], n


def orb(args: argparse.Namespace) -> None:
    images, depths, gt = load(args.seq, args.stride, args.max)
    out: dict[str, object] = {"gt": gt, "n": len(images)}
    for name, fn in (("orb-pnp", orb_pnp), ("orb-essential", orb_essential)):
        times = []
        for _ in range(args.runs):
            t0 = time.perf_counter()
            pos, nkey = fn(images, depths)
            times.append(time.perf_counter() - t0)
        out[f"{name}|positions"], out[f"{name}|seconds"], out[f"{name}|keyframes"] = pos, np.median(times), nkey
        print(f"{name}: n={len(images)} ate={ate(pos, gt):.4f} m, {np.median(times):.2f} s", flush=True)
    np.savez(args.out, **out)


def report(args: argparse.Namespace) -> None:
    for path in args.files:
        d = np.load(path)
        gt, n = d["gt"], int(d["n"])
        if "positions" in d:
            rows = [("ours", d["positions"], float(d["seconds"]))]
        else:
            rows = [
                (k.split("|")[0], d[k], float(d[k.replace("positions", "seconds")]))
                for k in d
                if k.endswith("positions")
            ]
        for name, pos, sec in rows:
            print(f"{name:14s} ate {ate(pos, gt):.4f} m  {sec:.2f} s  {1000 * sec / n:.1f} ms/frame  ({n} frames)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("phase", choices=["ours", "orb", "report"])
    p.add_argument("files", nargs="*", type=Path)
    p.add_argument(
        "--seq", type=Path, default=Path("../../../data/multiview/tum_independent/rgbd_dataset_freiburg1_room")
    )
    p.add_argument("--out", type=Path)
    p.add_argument("--model", default="aliked-lightglue")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--max", type=int)
    p.add_argument("--runs", type=int, default=3)
    a = p.parse_args()
    {"ours": ours, "orb": orb, "report": report}[a.phase](a)


if __name__ == "__main__":
    main()
