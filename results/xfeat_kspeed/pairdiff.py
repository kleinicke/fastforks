"""Per-pair pose errors of two eval_matching work dirs (same ref/mode layout): how many pairs differ and by how much.

    python results/xfeat_kspeed/pairdiff.py <work_a>/<ref>-<mode> <work_b>/<ref>-<mode> [seeds]

CPU only (OpenCV RANSAC). Seed 0 = eval_matching's seeds; seeds 1.. shift the match permutation and the RANSAC seed
to measure how much AUC moves with RANSAC randomness alone. Capped unit.
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import eval_matching as em

root = Path("/home/florian/projects/data/matching/megadepth1500")
pairs = em.load_pairs(root)


def load(d):
    k = {}
    for p in sorted(Path(d).glob("*.npz")):
        k |= dict(np.load(p).items())
    return k


def errors(kp, i, seed=0):
    name1, name2, k1, k2, r, t = pairs[i]
    with Image.open(root / "images" / name1) as a, Image.open(root / "images" / name2) as b:
        (w1, h1), (w2, h2) = a.size, b.size
    k1s, k2s = k1.copy(), k2.copy()
    k1s[:2] *= em.LONG_SIDE / max(w1, h1)
    k2s[:2] *= em.LONG_SIDE / max(w2, h2)
    rng = np.random.default_rng(i + 100003 * seed)
    out = []
    for run, x in enumerate(kp[str(i)]):
        cv2.setRNGSeed(i * em.N_RUNS + run + 7919 * seed)
        out.append(em.pose_error(k1s, k2s, x[rng.permutation(len(x))], r, t))
    return out


a, b = load(sys.argv[1]), load(sys.argv[2])
keys = sorted(set(a) & set(b), key=int)
same = sum(a[k].shape == b[k].shape and np.array_equal(a[k], b[k]) for k in keys)
ea, eb = [], []
for k in keys:
    ea += errors(a, int(k))
    eb += errors(b, int(k))
ea, eb = np.array(ea), np.array(eb)
d = eb - ea
print(f"pairs {len(keys)}, identical sampled matches {same}, errors {len(ea)}")
print("AUC5/10/20 a", [round(100 * v, 2) for v in em.pose_auc(ea, (5, 10, 20))],
      "b", [round(100 * v, 2) for v in em.pose_auc(eb, (5, 10, 20))])
print(f"|delta| > 1 deg: {(abs(d) > 1).sum()}, b worse {(d > 1).sum()}, b better {(d < -1).sum()}; "
      f"median error a {np.median(ea):.3f} b {np.median(eb):.3f}; under 5 deg a {(ea < 5).sum()} b {(eb < 5).sum()}")


def auc_of(job):
    which, seed = job
    kp = a if which == "a" else b
    e = np.array([x for k in keys for x in errors(kp, int(k), seed)])
    return which, seed, [round(100 * v, 2) for v in em.pose_auc(e, (5, 10, 20))]


seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 0
if seeds:
    with Pool(12) as pool:
        res = pool.map(auc_of, [(w, s) for s in range(seeds) for w in "ab"])
    for w in "ab":
        v = np.array([r[2] for r in res if r[0] == w])
        print(w, "AUC5 per seed", v[:, 0].tolist(), "mean", v.mean(0).round(2).tolist(), "std", v.std(0).round(2).tolist())
    d = np.array([r[2][0] for r in res if r[0] == "b"]) - np.array([r[2][0] for r in res if r[0] == "a"])
    print(json.dumps({"a": sys.argv[1], "b": sys.argv[2], "seeds": seeds, "auc5_delta_b_minus_a": d.round(2).tolist(),
                      "delta_mean": round(float(d.mean()), 2)}))
