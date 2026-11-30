# ruff: noqa: ARG001, E501, FBT001, FBT003, FURB122, PLC0415, PLR2004
"""Benchmark global point-cloud registration: fastforks `geometry.register` (GPU) vs Open3D (FPFH + RANSAC / FGR + ICP).

    python tools/bench_registration.py make                        # build the pairs (numpy only)
    ref-venvs/open3d/bin/python tools/bench_registration.py open3d --out F   # the Open3D references (CPU)
    python tools/bench_registration.py fastforks --device cuda --out F       # ours (under a GPU lock)

Data (3DMatch-style fragments from real laser scans): the 12 ETH3D high-resolution training scenes
(`data/multiview/eth3d_hr/<scene>/cache_960x640.npz`: laser depth for each DSLR image, COLMAP poses). A fragment is
the laser depth of one image unprojected in that camera's frame (every second pixel). Pairs of images of one scene
with overlap > 30 % (3DMatch) and 10-30 % (3DLoMatch; overlap = the smaller fraction of each fragment's points that
land within 2 % of the depth seen by the other camera), 10 + 5 per scene, seeded. The source fragment is turned by a
uniformly random rotation about its camera centre, so the ground-truth rotation is arbitrary (no prior). Voxel
size per pair = median source depth / 100, clipped to 2-30 cm (5 cm at 5 m: the 3DMatch setting). Both methods get
the same clouds, voxel size and normal orientation (towards the camera centre, the origin of each fragment).

Metrics: rotation error RRE (deg) and translation error RTE (in voxels: 6 voxels = 30 cm at 5 cm, the 3DMatch
threshold); registration recall = RRE < 15 deg and RTE < 6 voxels (3DMatch), and fine recall = RRE < 1 deg and RTE
< 1 voxel; median RRE / RTE over the recalled pairs; time per pair (all steps from the raw clouds: voxelization,
normals, FPFH, matching, global registration, ICP), median over pairs after one warm-up pair, and peak memory.
Open3D (MIT, 0.20, `ref-venvs/open3d`): the tutorial pipeline (voxel down, normals radius 2 v / 30 nn, FPFH
radius 5 v / 100 nn, RANSAC on mutual feature matches with edge-length 0.9 and distance 1.5 v checkers, 100k or 4M
iterations at confidence 0.999; or FGR), then point-to-plane ICP on clouds at v / 2 (threshold v, 50 iterations).
"""

from __future__ import annotations

import argparse
import json
import resource
import statistics
import sys
import time
from pathlib import Path

import numpy as np

DATA = Path("/home/florian/projects/data/multiview/eth3d_hr")
PAIRS = Path("/home/florian/projects/data/multiview/registration_eth3d")  # derived from ETH3D: CC BY-NC-SA 4.0
SCENES = (
    "courtyard",
    "delivery_area",
    "electro",
    "facade",
    "kicker",
    "meadow",
    "office",
    "pipes",
    "playground",
    "relief",
    "relief_2",
    "terrace",
)
STRIDE = 2
SEED = 0


def _rotation(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _fragment(depth: np.ndarray, k: np.ndarray, stride: int) -> np.ndarray:
    v, u = np.mgrid[0 : depth.shape[0] : stride, 0 : depth.shape[1] : stride]
    z = depth[v, u]
    ok = np.isfinite(z) & (z > 0)
    x = (u[ok] - k[0, 2]) / k[0, 0] * z[ok]
    y = (v[ok] - k[1, 2]) / k[1, 1] * z[ok]
    return np.stack([x, y, z[ok]], 1)


def _seen(points: np.ndarray, t_ab: np.ndarray, depth_b: np.ndarray, k_b: np.ndarray) -> float:
    """Fraction of `points` (camera a) that camera b sees at its laser depth (within 2 %)."""
    p = points @ t_ab[:3, :3].T + t_ab[:3, 3]
    z = p[:, 2]
    front = z > 0
    u = np.rint(p[front, 0] / z[front] * k_b[0, 0] + k_b[0, 2]).astype(np.int64)
    v = np.rint(p[front, 1] / z[front] * k_b[1, 1] + k_b[1, 2]).astype(np.int64)
    h, w = depth_b.shape
    ins = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    d = depth_b[v[ins], u[ins]]
    ok = np.isfinite(d) & (d > 0) & (np.abs(d - z[front][ins]) < 0.02 * d)
    return float(ok.sum()) / max(len(points), 1)


def make(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(SEED)
    PAIRS.mkdir(parents=True, exist_ok=True)
    index = []
    for scene in SCENES:
        z = np.load(DATA / scene / "cache_960x640.npz")
        depth, kk, c2w = z["depth_gt"], z["K"], z["c2w"]
        frags = [_fragment(depth[i], kk[i], 4) for i in range(len(depth))]  # coarse, for the overlap only
        buckets: dict[str, list[tuple[int, int, float]]] = {"3dmatch": [], "3dlomatch": []}
        for i in range(len(depth)):
            for j in range(i + 1, len(depth)):
                if len(frags[i]) < 2000 or len(frags[j]) < 2000:
                    continue
                t_ji = np.linalg.inv(c2w[j]) @ c2w[i]
                o = min(_seen(frags[i], t_ji, depth[j], kk[j]), _seen(frags[j], np.linalg.inv(t_ji), depth[i], kk[i]))
                if o > 0.3:
                    buckets["3dmatch"].append((i, j, o))
                elif o > 0.1:
                    buckets["3dlomatch"].append((i, j, o))
        for name, n in (("3dmatch", 10), ("3dlomatch", 5)):
            cand = buckets[name]
            pick = rng.choice(len(cand), size=min(n, len(cand)), replace=False) if cand else []
            for c in sorted(int(x) for x in pick):
                i, j, o = cand[c]
                src = _fragment(depth[i], kk[i], STRIDE)
                tgt = _fragment(depth[j], kk[j], STRIDE)
                aug = _rotation(rng)
                src = src @ aug.T  # turned about the camera centre
                t_gt = np.linalg.inv(c2w[j]) @ c2w[i]
                t_gt[:3, :3] = t_gt[:3, :3] @ aug.T  # target = R_gt @ source + t_gt
                voxel = float(np.clip(np.median(np.linalg.norm(src, axis=1)) / 100, 0.02, 0.3))
                pid = f"{scene}_{i:02d}_{j:02d}"
                np.savez_compressed(
                    PAIRS / f"{pid}.npz",
                    source=src.astype(np.float32),
                    target=tgt.astype(np.float32),
                    T=t_gt,
                    voxel=voxel,
                )
                index.append(
                    {
                        "pair": pid,
                        "scene": scene,
                        "set": name,
                        "overlap": round(o, 3),
                        "voxel": round(voxel, 4),
                        "source": len(src),
                        "target": len(tgt),
                    }
                )
                print(index[-1], flush=True)
    (PAIRS / "pairs.json").write_text(json.dumps(index, indent=1))
    readme = (
        "Point-cloud registration pairs from the ETH3D high-resolution training scenes (laser depth of one DSLR image per fragment,\n"
        "unprojected in its camera frame, every second pixel of the 960x640 cache), built by fastforks tools/bench_registration.py make\n"
        f"(seed {SEED}). source.npz: source [N,3] (randomly rotated about its camera centre), target [M,3], T [4,4] (target = R source + t), voxel.\n"
        "Licence: derived from ETH3D, CC BY-NC-SA 4.0 (https://www.eth3d.net/); benchmark use only.\n"
    )
    (PAIRS / "README.txt").write_text(readme)


def load_pairs(stop: int) -> list[dict]:
    index = json.loads((PAIRS / "pairs.json").read_text())
    return index[:stop] if stop else index


def errors(t_est: np.ndarray, t_gt: np.ndarray, voxel: float) -> dict:
    r = t_est[:3, :3].T @ t_gt[:3, :3]
    rre = float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))))
    rte = float(np.linalg.norm(t_est[:3, 3] - t_gt[:3, 3]) / voxel)
    return {"rre": rre, "rte": rte, "ok": rre < 15 and rte < 6, "fine": rre < 1 and rte < 1}


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def run_open3d(args: argparse.Namespace) -> None:
    import open3d as o3d  # ty: ignore[unresolved-import]

    reg = o3d.pipelines.registration
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)

    def cloud(p: np.ndarray) -> o3d.geometry.PointCloud:
        return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p.astype(np.float64)))

    def prep(pc: o3d.geometry.PointCloud, v: float, features: bool) -> tuple:
        d = pc.voxel_down_sample(v)
        d.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=2 * v, max_nn=30))
        d.orient_normals_towards_camera_location(np.zeros(3))
        f = (
            reg.compute_fpfh_feature(d, o3d.geometry.KDTreeSearchParamHybrid(radius=5 * v, max_nn=100))
            if features
            else None
        )
        return d, f

    def pipeline(method: str, src: np.ndarray, tgt: np.ndarray, v: float) -> np.ndarray:
        s, t = cloud(src), cloud(tgt)
        sd, sf = prep(s, v, True)
        td, tf = prep(t, v, True)
        if method == "fgr":
            opt = reg.FastGlobalRegistrationOption(maximum_correspondence_distance=0.5 * v)
            init = reg.registration_fgr_based_on_feature_matching(sd, td, sf, tf, opt).transformation
        else:
            iters = {"ransac-100k": 100_000, "ransac-4m": 4_000_000}[method]
            checkers = [
                reg.CorrespondenceCheckerBasedOnEdgeLength(0.9),
                reg.CorrespondenceCheckerBasedOnDistance(1.5 * v),
            ]
            init = reg.registration_ransac_based_on_feature_matching(
                sd,
                td,
                sf,
                tf,
                True,
                1.5 * v,
                reg.TransformationEstimationPointToPoint(False),
                3,
                checkers,
                reg.RANSACConvergenceCriteria(iters, 0.999),
            ).transformation
        sf2, _ = prep(s, v / 2, False)
        tf2, _ = prep(t, v / 2, False)
        out = reg.registration_icp(
            sf2, tf2, v, init, reg.TransformationEstimationPointToPlane(), reg.ICPConvergenceCriteria(max_iteration=50)
        )
        return np.asarray(out.transformation)

    rows = []
    pairs = load_pairs(args.stop)
    for method in args.methods.split(","):
        base = _rss_mb()
        times = []
        for n, item in enumerate([pairs[0], *pairs]):
            z = np.load(PAIRS / f"{item['pair']}.npz")
            t0 = time.perf_counter()
            t_est = pipeline(method, z["source"], z["target"], float(z["voxel"]))
            dt = time.perf_counter() - t0
            if n == 0:
                continue  # warm-up
            times.append(dt)
            row = {
                "part": "pair",
                "method": f"open3d-{method}",
                "device": "cpu",
                **item,
                **errors(t_est, z["T"], float(z["voxel"])),
                "s": dt,
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
        summary(
            rows,
            f"open3d-{method}",
            times,
            {
                "peak_rss_mb": _rss_mb() - base,
                "threads": o3d.utility.get_num_threads() if hasattr(o3d.utility, "get_num_threads") else None,
            },
        )
    write(args.out, rows)


def summary(rows: list[dict], method: str, times: list[float], extra: dict) -> None:
    mine = [r for r in rows if r["method"] == method and r["part"] == "pair"]
    for subset in ("3dmatch", "3dlomatch", "all"):
        rr = [r for r in mine if subset in {"all", r["set"]}]
        if not rr:
            continue
        good = [r for r in rr if r["ok"]]
        row = {
            "part": "summary",
            "method": method,
            "set": subset,
            "pairs": len(rr),
            "recall": len(good) / len(rr),
            "fine_recall": sum(r["fine"] for r in rr) / len(rr),
            "rre_median": statistics.median(r["rre"] for r in good) if good else None,
            "rte_median_voxels": statistics.median(r["rte"] for r in good) if good else None,
            "s_median": statistics.median(times),
            **extra,
        }
        rows.append(row)
        print(json.dumps(row), flush=True)


def write(out: str | None, rows: list[dict]) -> None:
    if out:
        with Path(out).open("a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


def run_fastforks(args: argparse.Namespace) -> None:
    import torch

    from fastforks.stereo import geometry as g

    dev = torch.device(args.device)
    rows = []
    pairs = load_pairs(args.stop)
    method = f"fastforks-{args.device}"
    times = []
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    base = _rss_mb()
    for n, item in enumerate([pairs[0], *pairs]):
        z = np.load(PAIRS / f"{item['pair']}.npz")
        src, tgt = torch.from_numpy(z["source"]).to(dev), torch.from_numpy(z["target"]).to(dev)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        r = g.register(src, tgt, voxel=float(z["voxel"]))
        t_est = r.matrix.cpu().double().numpy()
        dt = time.perf_counter() - t0
        if n == 0:
            continue
        times.append(dt)
        row = {
            "part": "pair",
            "method": method,
            "device": args.device,
            **item,
            **errors(t_est, z["T"], float(z["voxel"])),
            "s": dt,
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    extra = {"peak_rss_mb": _rss_mb() - base}
    if dev.type == "cuda":
        extra |= {
            "gpu_alloc_mb": torch.cuda.max_memory_allocated() / 2**20,
            "gpu_reserved_mb": torch.cuda.max_memory_reserved() / 2**20,
            "gpu": torch.cuda.get_device_name(),
        }
    else:
        extra |= {"threads": torch.get_num_threads()}
    summary(rows, method, times, extra)
    write(args.out, rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("what", choices=["make", "open3d", "fastforks"])
    p.add_argument("--methods", default="ransac-100k,fgr,ransac-4m")
    p.add_argument("--device", default="cuda")
    p.add_argument("--stop", type=int, default=0)
    p.add_argument("--out")
    args = p.parse_args()
    {"make": make, "open3d": run_open3d, "fastforks": run_fastforks}[args.what](args)


if __name__ == "__main__":
    sys.exit(main())
