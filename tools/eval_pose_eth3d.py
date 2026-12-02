# ruff: noqa: PLC0415
"""Two-view and absolute pose on real ETH3D photos: fastforks RANSAC vs OpenCV and PoseLib on the same matches.

    python tools/eval_pose_eth3d.py match --work DIR                    # GPU: RoMa v2 matches (under a GPU lock)
    python tools/eval_pose_eth3d.py score --work DIR --task relative|absolute --out F \
        --method opencv|usac|poselib|portable|kernels [--jobs 16]

Data: the 12 ETH3D high-resolution training scenes (`data/multiview/eth3d_hr/<scene>/cache_960x640.npz`: DSLR
photos at 960 x 640, intrinsics, COLMAP poses and the laser-scan depth of each photo). Pairs: up to 20 per scene
(seeded) among the image pairs whose overlap (share of one photo's laser points that the other photo sees at its
laser depth, the smaller of both ways) is 15-60 %: 216 pairs (pipes and delivery_area have fewer), wide baselines.
`match`: RoMa v2 (`fastforks.matching`, kernels) matches each pair at 960 x 640 and draws 5000 matches five times
(`MatchingResult.matches`, balanced, seeds 0-4).

`score`, as `tools/eval_pose.py` / `tools/eval_absolute.py` (the same solvers and options, confidence 0.99999, at
most 1000 iterations):

- `relative`: essential matrix from the 5000 matches, threshold 0.5 px over the mean focal length; error =
  max(rotation, translation angle) in degrees, AUC@1/2/5/10/20 over 216 x 5 poses (AUC@1/2 separate
  the methods: the matches are good, AUC@5 is near 97).
- `absolute`: the matches whose photo-1 pixel has a laser depth become 3D points in camera 1 (real geometry, no
  synthetic outliers: the wrong matches are the outliers); camera 2 is localized from 2000 of them (repeated if
  fewer), threshold 2 px; error = max(rotation error, atan(|t - t_gt| / median point depth)).

CPU methods run one item per call in `--jobs` processes (single-threaded), GPU methods in batches; one JSON row per
run is appended to `--out`.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_absolute
import eval_pose
from bench_registration import DATA, SCENES, _fragment, _seen
from eval_matching import pose_auc

ROOT = Path(__file__).resolve().parents[1]
PAIRS_PER_SCENE, RUNS, N_MATCHES, N_ABSOLUTE = 20, 5, 5000, 2000
OVERLAP = (0.15, 0.6)


def pairs(scene: str, rng: np.random.Generator) -> list[tuple[int, int, float]]:
    """`PAIRS_PER_SCENE` image pairs of `scene` with an overlap in `OVERLAP` (seeded)."""
    z = np.load(DATA / scene / "cache_960x640.npz")
    depth, kk, c2w = z["depth_gt"], z["K"], z["c2w"]
    frags = [_fragment(depth[i], kk[i], 8) for i in range(len(depth))]
    out = []
    for i in range(len(depth)):
        for j in range(i + 1, len(depth)):
            t_ji = np.linalg.inv(c2w[j]) @ c2w[i]
            o = min(_seen(frags[i], t_ji, depth[j], kk[j]), _seen(frags[j], np.linalg.inv(t_ji), depth[i], kk[i]))
            if OVERLAP[0] <= o <= OVERLAP[1]:
                out.append((i, j, o))
    pick = rng.choice(len(out), min(PAIRS_PER_SCENE, len(out)), replace=False)
    return [out[p] for p in sorted(pick)]


def match(a: argparse.Namespace) -> None:
    import torch

    from fastforks import matching

    rng = np.random.default_rng(0)
    model = matching.load("romav2", mode="kernels", device="cuda")
    a.work.mkdir(parents=True, exist_ok=True)
    times = []
    for scene in SCENES:
        z = np.load(DATA / scene / "cache_960x640.npz")
        rows = []
        for i, j, o in pairs(scene, rng):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            res = model(z["images"][i], z["images"][j])
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
            runs = []
            for s in range(RUNS):
                p1, p2 = res.matches(N_MATCHES, seed=s)  # ty: ignore[too-many-positional-arguments, unknown-argument]
                x = torch.cat([p1, p2], 1).cpu().numpy()
                runs.append(np.resize(x, (N_MATCHES, 4)))  # repeat rows if fewer
            rows.append((i, j, o, np.stack(runs)))
        np.savez(
            a.work / f"{scene}.npz",
            ij=np.array([(i, j) for i, j, _, _ in rows]),
            overlap=np.array([o for _, _, o, _ in rows]),
            x=np.stack([x for *_, x in rows]),
        )
        print(scene, len(rows), flush=True)
    info = {"matcher": "romav2-kernels", "s_per_pair_median": statistics.median(times[1:]), "pairs": len(times)}
    info["peak_reserved_mb"] = round(torch.cuda.max_memory_reserved() / 2**20)
    (a.work / "match.json").write_text(json.dumps(info))


def items(work: Path, task: str) -> list[tuple]:
    out = []
    for scene in SCENES:
        z, m = np.load(DATA / scene / "cache_960x640.npz"), np.load(work / f"{scene}.npz")
        kk, c2w, depth = z["K"], z["c2w"], z["depth_gt"]
        for p, (i, j) in enumerate(m["ij"]):
            t_ji = np.linalg.inv(c2w[j]) @ c2w[i]  # camera 1 -> camera 2
            r, t = t_ji[:3, :3], t_ji[:3, 3]
            for s, x in enumerate(m["x"][p].astype(np.float64)):
                seed = len(out)
                if task == "relative":
                    out.append((x, kk[i], kk[j], r, t, seed))
                    continue
                u = np.clip(np.rint(x[:, 0]).astype(int), 0, depth.shape[2] - 1)
                v = np.clip(np.rint(x[:, 1]).astype(int), 0, depth.shape[1] - 1)
                d = depth[i, v, u]
                ok = np.isfinite(d) & (d > 0)
                k = np.linalg.inv(kk[i])
                pts = (np.c_[x[ok, :2], np.ones(ok.sum())] @ k.T) * d[ok, None]
                keep = np.random.default_rng(seed).permutation(len(pts))[:N_ABSOLUTE]
                p2, pts = np.resize(x[ok, 2:][keep], (N_ABSOLUTE, 2)), np.resize(pts[keep], (N_ABSOLUTE, 3))
                out.append((p2, pts, kk[j], r, t, float(np.median(pts[:, 2])), seed + 1000 * s))
    return out


def score(a: argparse.Namespace) -> None:
    rel = a.task == "relative"
    its = items(a.work, a.task)
    thr = 0.5 if rel else 2.0
    mod = eval_pose if rel else eval_absolute
    t0 = time.perf_counter()
    if a.method in {"portable", "kernels"}:
        errors, info = mod.gpu(its, a.method, 600, 100, thr=thr)
    else:
        fns = {"opencv": partial(mod.run_opencv, thr=thr), "poselib": partial(mod.run_poselib, thr=thr)}
        if rel:
            fns["usac"] = partial(mod.run_opencv, usac=True, thr=thr)  # ty: ignore[unknown-argument]
        with Pool(a.jobs) as pool:
            res = pool.map(fns[a.method], its, chunksize=8)
        errors, wall = [e for e, _ in res], time.perf_counter() - t0
        info = {
            "jobs": a.jobs,
            "ms_per_item_single": round(statistics.median([d for _, d in res]), 2),
            "items_per_s": round(len(its) / wall, 1),
        }
    auc = [round(100 * v, 2) for v in pose_auc(np.array(errors), (1, 2, 5, 10, 20))]
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
    ).stdout.strip()
    row = {"task": a.task, "method": a.method, "threshold_px": thr, "n": len(its), "auc1": auc[0], "auc2": auc[1]}
    row |= {
        "auc5": auc[2],
        "auc10": auc[3],
        "auc20": auc[4],
        "median_err_deg": round(float(np.median(errors)), 3),
        "commit": commit,
        **info,
    }
    row |= {"date": time.strftime("%Y-%m-%d"), "cpu_count": os.cpu_count()}
    print(json.dumps(row), flush=True)
    with a.out.open("a") as f:
        f.write(json.dumps(row) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("match", "score"))
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--task", choices=("relative", "absolute"), default="relative")
    ap.add_argument("--method", choices=("opencv", "usac", "poselib", "portable", "kernels"), default="kernels")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    match(a) if a.step == "match" else score(a)


if __name__ == "__main__":
    main()
