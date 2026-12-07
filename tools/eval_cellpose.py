"""Instance-segmentation AP of Cellpose-SAM on the 2018 Data Science Bowl nuclei (BBBC038 stage1_train, CC0).

    FASTFORKS_DATA=... FF_CELLPOSE_REPO=<repos/cellpose> PYTHONPATH=<ref-venvs/cellpose> \
        python tools/eval_cellpose.py --tiers upstream,upstream16,portable32,portable --every 5 --out out/cp

Images: `FASTFORKS_DATA/cellpose_sam/dsb2018/images` (`DataTorchio/nuclei-segmentation-dsb2018` on Hugging Face: the
670 stage1_train images with the official per-nucleus masks as COCO polygons), sorted by file name, every `--every`-th
file (`--every 5`: 134 images, 6270 nuclei; dataset `dsb2018-every5`). Gray images go in as RGB, one call each, no
diameter or channel setting (the card's defaults). Score per image, then the mean over images (the Cellpose paper's
average precision): matched masks (one-to-one, Hungarian on IoU) at IoU threshold t count as TP,
`AP_t = TP / (TP + FP + FN)`; `ap50`, `ap75`, `ap90`, and `dsb` = the mean over t = 0.50, 0.55 ... 0.95 (the DSB 2018
metric).

Tiers: `upstream` (the authors' `CellposeModel.eval`, fp32), `upstream16` (its default `use_bfloat16`), `portable32`,
`portable` (card dtype), `kernels` (card dtype, kernels mode).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS = np.arange(0.5, 0.96, 0.05)
TIERS = {
    "upstream": ("upstream", "float32", "fp32"),
    "upstream16": ("upstream-fp16", "bfloat16", "bf16"),
    "portable32": ("portable", "float32", None),
    "portable": ("portable", "float16", None),
    "kernels": ("kernels", "float16", None),
}


def files(every: int) -> list[Path]:
    return sorted((Path(os.environ["FASTFORKS_DATA"]) / "cellpose_sam" / "dsb2018" / "images").glob("*.png"))[::every]


def truth(every: int) -> dict[str, np.ndarray]:
    """Label maps (0 = background, 1..N nuclei) of the files, rasterised from the COCO polygons."""
    import cv2  # noqa: PLC0415

    root = Path(os.environ["FASTFORKS_DATA"]) / "cellpose_sam" / "dsb2018"
    d = json.loads((root / "annotations.json").read_text())
    by_name = {i["file_name"]: i for i in d["images"]}
    anns: dict[int, list[dict[str, Any]]] = {}
    for a in d["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)
    out = {}
    for p in files(every):
        info = by_name[p.name]
        lab = np.zeros((info["height"], info["width"]), np.int32)
        for k, a in enumerate(anns.get(info["id"], []), 1):
            for poly in a["segmentation"]:
                cv2.fillPoly(lab, [np.round(np.array(poly).reshape(-1, 2)).astype(np.int32)], k)
        out[p.name] = lab
    return out


def average_precision(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """`TP / (TP + FP + FN)` at each of `THRESHOLDS` for two label maps."""
    ng, npred = int(gt.max()), int(pred.max())
    if ng == 0 and npred == 0:
        return np.ones(len(THRESHOLDS))
    if ng == 0 or npred == 0:
        return np.zeros(len(THRESHOLDS))
    ov = np.zeros((ng + 1, npred + 1), np.int64)
    np.add.at(ov, (gt.ravel(), pred.ravel()), 1)
    ag, ap = ov.sum(1)[1:], ov.sum(0)[1:]
    iou = ov[1:, 1:] / (ag[:, None] + ap[None] - ov[1:, 1:] + 1e-9)
    r, c = linear_sum_assignment(-iou)
    matched = iou[r, c]
    tp = np.array([(matched >= t).sum() for t in THRESHOLDS])
    return tp / (ng + npred - tp)


def predictor(tier: str) -> Any:  # noqa: ANN401
    """HWC uint8 RGB numpy -> label map [H, W] int."""
    from fastforks._core import registry  # noqa: PLC0415

    if tier.startswith("upstream"):
        import importlib  # noqa: PLC0415

        sys.path.insert(0, os.environ["FF_CELLPOSE_REPO"])
        models = importlib.import_module("cellpose.models")
        card, variant = registry.resolve("detection", "cellpose-sam")
        (weights,) = registry.weights(card, variant)
        net = models.CellposeModel(gpu=True, pretrained_model=str(weights), use_bfloat16=tier == "upstream16")
        return lambda img: net.eval(img)[0]
    import fastforks.detection as det  # noqa: PLC0415

    mode = "kernels" if tier == "kernels" else "portable"
    m = det.load("cellpose-sam", mode=mode, device="cuda", dtype="float32" if tier == "portable32" else None)

    def call(img: np.ndarray) -> np.ndarray:
        masks = m(img).masks  # [N, H, W] bool, best score first
        lab = torch.zeros(masks.shape[1:], dtype=torch.int32, device=masks.device)
        for k in range(masks.shape[0] - 1, -1, -1):  # the best mask wins on overlap
            lab[masks[k].bool()] = k + 1
        return lab.cpu().numpy()

    return call


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tiers", default="portable32,portable")
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    gts = truth(a.every)
    paths = files(a.every)
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
    )
    for tier in a.tiers.split(","):
        mode, dtype, how = TIERS[tier]
        fn = predictor(tier)
        imgs = [np.asarray(Image.open(p).convert("RGB")) for p in paths]
        for im in imgs[:3]:
            fn(im)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        scores, times = [], []
        for p, im in zip(paths, imgs, strict=True):
            torch.cuda.synchronize()
            t = time.perf_counter()
            lab = fn(im)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
            scores.append(average_precision(gts[p.name], np.asarray(lab)))
        s = np.mean(scores, 0)
        metrics = {"ap50": round(float(s[0]) * 100, 2), "ap75": round(float(s[5]) * 100, 2),
                   "ap90": round(float(s[8]) * 100, 2), "dsb": round(float(s.mean()) * 100, 2)}  # fmt: skip
        row = {
            "ref": "cellpose-sam", "task": "detection", "tier": tier, "mode": mode, "dtype": dtype, "how": how,
            "dataset": f"dsb2018-every{a.every}", "n": len(paths), "metrics": metrics,
            "ms_per_img": round(float(np.median(times)) * 1e3, 2),
            "peak_alloc_mb": round(torch.cuda.max_memory_allocated() / 2**20),
            "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20),
            "commit": commit.stdout.strip(), "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
            "date": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "python tools/eval_cellpose.py " + " ".join(sys.argv[1:]),
        }  # fmt: skip
        print(json.dumps(row), flush=True)
        with (a.out / "rows.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        del fn
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
