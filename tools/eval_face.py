"""Face verification accuracy of LVFace on CALFW (Cross-Age LFW), 10-fold protocol.

    FF_LVFACE_REPO=<LVFace clone> python tools/eval_face.py lvface-t lvface-s --tiers upstream,portable32,portable \
        --out out/face

`FASTFORKS_DATA`/face/calfw: `pairs.csv` (the official 6000 pairs: 3000 same-identity cross-age, 3000 different; 10
folds of 600; `marcelohaps/calfw` on Hugging Face) and `raw/images/*/*.jpg`, the 12174 photos of 250 x 250. The face
nearest the centre of each photo (RetinaFace ResNet-50) is aligned with `pose.align_faces`; `--out/crops.npy` keeps
the crops for the next run. (The data set's own `aligned` images are not aligned to the 112 x 112 template: whole
heads with black borders, on which every recognition network fails.) The descriptors of all faces (one call each, RGB
uint8); per pair the cosine similarity; the standard LFW protocol: for each fold the threshold that is most accurate
on the other nine folds, the accuracy on that fold, averaged over the 10 folds (`acc`, %; `threshold` = the mean of
the 10); `auc` = area under the ROC curve over all 6000 pairs (%).

Tiers: `upstream` (the authors' `backbones.get_model` with their weights, fp32, resize + (x - 0.5) / 0.5 as
`tools/golden/lvface.py`), `upstream16` (`torch.autocast` float16), `portable32`, `portable`, `kernels`.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from _prefetch import prefetch

ROOT = Path(__file__).resolve().parents[1]
TIERS = {
    "upstream": ("upstream", "float32", "fp32"),
    "upstream16": ("upstream-fp16", "float16", "autocast"),
    "portable32": ("portable", "float32", None),
    "portable": ("portable", "float16", None),
    "kernels": ("kernels", "float16", None),
}


def pairs() -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """(sorted unique photo paths, index pairs [6000, 2], same [6000] bool, fold [6000])."""
    root = Path(os.environ["FASTFORKS_DATA"]) / "face" / "calfw"
    rows = list(csv.DictReader((root / "pairs.csv").open()))
    names = sorted({r[k] for r in rows for k in ("image_a_raw_path", "image_b_raw_path")})
    idx = {n: i for i, n in enumerate(names)}
    ab = np.array([[idx[r["image_a_raw_path"]], idx[r["image_b_raw_path"]]] for r in rows])
    same = np.array([int(r["is_same"]) for r in rows], bool)
    fold = np.array([int(r["fold_id"]) for r in rows])
    return [str(root / "raw" / n) for n in names], ab, same, fold


def read(p: str) -> np.ndarray:
    return np.ascontiguousarray(cv2.imread(p)[..., ::-1])


def aligned(paths: list[str], cache: Path) -> np.ndarray:
    """The aligned face of every photo: RGB uint8 `[N, 112, 112, 3]`."""
    if cache.exists():
        return np.load(cache, mmap_mode="r")
    from fastforks import pose  # noqa: PLC0415
    from fastforks.pose import faces  # noqa: PLC0415

    detector = pose.load("retinaface-resnet50", score_threshold=0.3)
    crops, missed = [], []
    for p, img in zip(paths, prefetch(read, paths, workers=4), strict=True):
        x = torch.from_numpy(img).to(detector.device).permute(2, 0, 1).float() / 255
        middle = torch.tensor([x.shape[2] / 2, x.shape[1] / 2], device=x.device)
        found = sorted(faces.landmarks(detector, x), key=lambda k: float((k.mean(0) - middle).norm()))
        if not found:  # LFW photos are centred on the face: the template at their usual scale
            missed.append(p)
            template = torch.tensor(faces._TEMPLATES["arcface"][1], device=x.device)  # noqa: SLF001
            found = [(template - 56) * 1.15 + middle]
        c = faces.crop(x, found[0], "arcface")[0]
        crops.append((c.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy())
    print(f"{len(crops)} faces aligned, none found in {len(missed)}: {missed[:5]}", flush=True)
    np.save(cache, np.stack(crops))
    return np.stack(crops)


def predictor(ref: str, tier: str) -> Any:  # noqa: ANN401
    """RGB uint8 [112, 112, 3] CUDA tensor CHW -> unit descriptor [D]."""
    from fastforks._core import registry  # noqa: PLC0415

    if tier.startswith("upstream"):
        import importlib  # noqa: PLC0415

        sys.path.insert(0, str(ROOT / "tools" / "golden"))
        g = importlib.import_module("lvface")
        card, variant = registry.resolve("retrieval", ref)
        (weights,) = registry.weights(card, variant)
        net = g.network(Path(os.environ["FF_LVFACE_REPO"]), g.NAMES[ref.rsplit("-", 1)[1]], Path(weights)).cuda()

        def call(x: torch.Tensor) -> torch.Tensor:
            with torch.inference_mode(), torch.autocast("cuda", torch.float16, enabled=tier == "upstream16"):
                return g.predict(net, x[None].float() / 255)[0]

        return call
    from fastforks import retrieval  # noqa: PLC0415

    mode = "kernels" if tier == "kernels" else "portable"
    m = retrieval.load(ref, mode=mode, device="cuda", **({"dtype": "float32"} if tier == "portable32" else {}))
    return lambda x: F.normalize(m(x).descriptor.float(), dim=-1)


def folds_accuracy(sim: np.ndarray, same: np.ndarray, fold: np.ndarray) -> tuple[float, float]:
    """The accuracy (%) and the mean threshold of the 10 folds."""
    accs, thresholds = [], []
    for k in range(1, 11):
        tr, te = fold != k, fold == k
        cand = np.sort(sim[tr])
        best = max(((sim[tr] > t) == same[tr]).mean() for t in cand[:: max(1, len(cand) // 600)])
        t = next(t for t in cand if ((sim[tr] > t) == same[tr]).mean() == best)
        accs.append(((sim[te] > t) == same[te]).mean())
        thresholds.append(t)
    return float(np.mean(accs)) * 100, float(np.mean(thresholds))


def auc(sim: np.ndarray, same: np.ndarray) -> float:
    order = sim.argsort().argsort() + 1.0
    npos, nneg = same.sum(), (~same).sum()
    return float((order[same].sum() - npos * (npos + 1) / 2) / (npos * nneg)) * 100


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("refs", nargs="+")
    ap.add_argument("--tiers", default="portable32,portable,kernels")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    paths, ab, same, fold = pairs()
    crops = aligned(paths, a.out / "crops.npy")
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
    )
    for ref in a.refs:
        for tier in a.tiers.split(","):
            mode, dtype, how = TIERS[tier]
            try:
                fn = predictor(ref, tier)
            except Exception as e:  # noqa: BLE001 - no kernels backend etc.
                print("SKIP", ref, tier, type(e).__name__, str(e)[:150], flush=True)
                continue
            for _ in range(3):
                fn(torch.randint(0, 255, (3, 112, 112), dtype=torch.uint8, device="cuda"))
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            out, times = [], []
            for img in crops:
                x = torch.from_numpy(np.array(img)).cuda().permute(2, 0, 1)
                torch.cuda.synchronize()
                t = time.perf_counter()
                d = fn(x)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t)
                out.append(F.normalize(d.float(), dim=-1))
            e = torch.stack(out)
            sim = (e[ab[:, 0]] * e[ab[:, 1]]).sum(-1).cpu().numpy()
            acc, threshold = folds_accuracy(sim, same, fold)
            metrics = {"acc": round(acc, 2), "auc": round(auc(sim, same), 2), "threshold": round(threshold, 3)}
            row = {
                "ref": ref, "task": "retrieval", "tier": tier, "mode": mode, "dtype": dtype, "how": how,
                "dataset": "calfw-6000-pairs", "n": len(ab), "metrics": metrics,
                "ms_per_img": round(float(np.median(times)) * 1e3, 2),
                "peak_alloc_mb": round(torch.cuda.max_memory_allocated() / 2**20),
                "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20),
                "commit": commit.stdout.strip(), "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                "date": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                "command": "python tools/eval_face.py " + " ".join(sys.argv[1:]),
            }  # fmt: skip
            print(json.dumps(row), flush=True)
            with (a.out / "rows.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            del fn
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
