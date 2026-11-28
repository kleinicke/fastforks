# ruff: noqa: PLR0915, S311, PLR2004, DTZ011
"""Few-shot anomaly accuracy and speed of `fastforks.features.anomaly` on VisA (CC BY 4.0): image and pixel AUROC.

    python -I tools/eval_anomaly.py --data DIR/VisA_raw --shots 4 --out results/anomaly_visa_dinov2-vits14_4shot.json

`DIR` is the extracted VisA_20220922.tar (`split_csv/1cls.csv`, one folder per object). Per object: a seeded random
choice of `--shots` normal train images builds the bank; every test image is scored; AUROC of the image scores
(normal vs anomalous) and of all pixels (heat map and mask both reduced to a long side of 256). Speed: median
`bank.score` time of the test images after one warm-up call; memory: peak CUDA allocated / reserved of the run.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as tf
from PIL import Image

from fastforks.features import anomaly

_POOL = 256


def auroc(score: torch.Tensor, label: torch.Tensor) -> float:
    """Area under the ROC curve (rank statistic; ties get the mean rank) of float `score` and bool `label`."""
    order = score.argsort()
    ranks = torch.empty_like(score)
    ranks[order] = torch.arange(1, len(score) + 1, dtype=score.dtype, device=score.device)
    s = score[order]
    _, inv, cnt = torch.unique_consecutive(s, return_inverse=True, return_counts=True)
    mean = torch.zeros(len(cnt), dtype=score.dtype, device=score.device).index_add_(0, inv, ranks[order]) / cnt
    ranks[order] = mean[inv]
    pos = int(label.sum())
    neg = len(label) - pos
    return float((ranks[label].sum() - pos * (pos + 1) / 2) / (pos * neg))


def _image(path: Path, dev: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.asarray(Image.open(path).convert("RGB"))).to(dev).permute(2, 0, 1).float() / 255


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--model", default="dinov2-vits14")
    ap.add_argument("--shots", type=int, default=4)
    ap.add_argument("--size", type=int, default=448)
    ap.add_argument("--layers", type=int, nargs="*", default=[])
    ap.add_argument("--coreset", type=float, default=None)
    ap.add_argument("--objects", nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    rows = list(csv.DictReader((a.data / "split_csv" / "1cls.csv").open()))
    objects = a.objects or sorted({r["object"] for r in rows})
    torch.cuda.reset_peak_memory_stats()
    result: dict[str, dict] = {}
    times: list[float] = []
    for obj in objects:
        train = [r for r in rows if r["object"] == obj and r["split"] == "train"]
        test = [r for r in rows if r["object"] == obj and r["split"] == "test"]
        shots = random.Random(a.seed).sample(train, a.shots)
        t0 = time.perf_counter()
        bank = anomaly.fit(
            [_image(a.data / r["image"], dev) for r in shots],
            model=a.model, size=a.size, layers=a.layers, coreset=a.coreset, seed=a.seed,
        )  # fmt: skip
        torch.cuda.synchronize()
        fit_s = time.perf_counter() - t0
        bank.score(_image(a.data / test[0]["image"], dev))  # warm-up
        scores, labels, heats, masks, ts = [], [], [], [], []
        for r in test:
            img = _image(a.data / r["image"], dev)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            res = bank.score(img)
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
            scores.append(res.score)
            anomalous = r["label"] == "anomaly"
            labels.append(anomalous)
            if anomalous:
                m = torch.from_numpy(np.asarray(Image.open(a.data / r["mask"]).convert("L")) > 0).to(dev)
            else:
                m = torch.zeros(img.shape[-2:], dtype=torch.bool, device=dev)
            s = _POOL / max(m.shape)
            hw = (round(m.shape[0] * s), round(m.shape[1] * s))
            heats.append(tf.interpolate(res.heatmap[None, None], hw, mode="bilinear")[0, 0].flatten())
            masks.append(tf.interpolate(m[None, None].float(), hw, mode="nearest")[0, 0].flatten() > 0.5)
        t_img = auroc(torch.tensor(scores, device=dev), torch.tensor(labels, device=dev))
        t_pix = auroc(torch.cat(heats), torch.cat(masks))
        times += ts
        result[obj] = {
            "image_auroc": round(100 * t_img, 2), "pixel_auroc": round(100 * t_pix, 2),
            "fit_s": round(fit_s, 3), "bank_patches": len(bank.features), "test": len(test),
        }  # fmt: skip
        print(obj, result[obj], flush=True)
    mean = {k: round(statistics.fmean(v[k] for v in result.values()), 2) for k in ("image_auroc", "pixel_auroc")}
    head = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    out = {
        "command": "python -I " + " ".join(sys.argv), "commit": head, "date": str(date.today()),
        "gpu": torch.cuda.get_device_name(), "model": a.model, "shots": a.shots, "size": a.size, "layers": a.layers,
        "coreset": a.coreset, "seed": a.seed, "dataset": "VisA 1cls split (CC BY 4.0)", "mean": mean,
        "score_ms_median": round(1000 * statistics.median(times), 2), "images_timed": len(times),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20), "objects": result,
    }  # fmt: skip
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print("mean", mean, "score_ms_median", out["score_ms_median"], "peak MiB", out["peak_allocated_mib"])


if __name__ == "__main__":
    main()
