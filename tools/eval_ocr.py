# ruff: noqa: E501, PLW1510, SLF001
"""Text-recognition accuracy of the PP-OCR recognisers on IIIT5K test word crops (lexicon-free).

    python tools/eval_ocr.py ppocrv6-tiny ppocrv6-small --tiers portable32,portable,kernels --out out/ocr [--every 1]

`FASTFORKS_DATA`/ocr/iiit5k/IIIT5K/{testdata.mat,test/*.png} (3000 cropped words). Each crop goes through the model's
own recogniser stage (crop -> `rec_batches` -> recogniser -> CTC decoding, the pipeline's steps after the detector), as the
2026-11-17 PP-OCRv5 rows. Prediction and label are compared case-insensitively on ASCII letters and digits only: word
accuracy (exact match) and normalised edit similarity `ned` (1 - Levenshtein / max length, mean over words), %.
One JSON line per model and tier (docs/data/ocr_eval.jsonl schema).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
TIERS = {"portable32": ("portable", "float32"), "portable": ("portable", None), "kernels": ("kernels", None)}


def norm(s: str) -> str:
    """Lower case, ASCII letters and digits only."""
    return re.sub(r"[^a-z0-9]", "", s.lower())


def edit(a: str, b: str) -> int:
    """Levenshtein distance."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def samples(every: int) -> list[tuple[Path, str]]:
    from scipy.io import loadmat  # noqa: PLC0415

    root = Path(os.environ["FASTFORKS_DATA"]) / "ocr" / "iiit5k" / "IIIT5K"
    t = loadmat(str(root / "testdata.mat"))["testdata"][0]
    return [(root / str(r[0][0]), str(r[1][0])) for r in t][::every]


@torch.no_grad()
def recognise(model, bgr: torch.Tensor) -> str:  # noqa: ANN001
    from fastforks.ocr._runner import ctc_decode_best, rec_batches  # noqa: PLC0415

    r = model._runner
    out = []
    for _, x in rec_batches([bgr], 8):
        out += ctc_decode_best(*r._ctc_best(r._recognise(x)), r.chars)[0]
    return out[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("refs", nargs="+")
    ap.add_argument("--tiers", default="portable32,portable,kernels")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from fastforks import ocr  # noqa: PLC0415

    data = samples(a.every)
    imgs = [torch.from_numpy(cv2.imread(str(p))).permute(2, 0, 1).contiguous() for p, _ in data]  # BGR uint8 [3, h, w]
    commit = subprocess.run(
        ["git", "log", "-1", "--format=%h", "--", "src"], capture_output=True, text=True, cwd=ROOT
    ).stdout.strip()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for ref in a.refs:
        for tier in a.tiers.split(","):
            mode, dtype = TIERS[tier]
            try:
                m = ocr.load(ref, mode=mode, device="cuda", **({"dtype": dtype} if dtype else {}))
            except Exception as e:  # noqa: BLE001
                print("SKIP", ref, tier, type(e).__name__, str(e)[:150])
                continue
            for img in imgs[:3]:  # warm-up
                recognise(m, img.cuda())
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            ok, ned, ts = 0, 0.0, []
            for (_, gt), img in zip(data, imgs, strict=True):
                x = img.cuda()
                torch.cuda.synchronize()
                t = time.perf_counter()
                pred = norm(recognise(m, x))
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t)
                g = norm(gt)
                ok += pred == g
                ned += 1 - edit(pred, g) / max(len(pred), len(g), 1)
            n = len(data)
            row = {
                "ref": ref,
                "task": "ocr",
                "tier": tier,
                "mode": mode,
                "dtype": str(m._runner.dtype).removeprefix("torch."),
                "dataset": "iiit5k-test-lexicon-free" if a.every == 1 else f"iiit5k-test-every{a.every}-lexicon-free",
                "n": n,
                "metrics": {"word_accuracy": round(100 * ok / n, 2), "ned": round(100 * ned / n, 2)},
                "ms_per_img": round(1e3 * float(np.median(ts)), 3),
                "peak_alloc_mb": int(torch.cuda.max_memory_allocated() / 2**20),
                "peak_reserved_mb": int(torch.cuda.max_memory_reserved() / 2**20),
                "note": "Recogniser stage on ground-truth word crops, lexicon-free, case-insensitive ASCII alphanumeric text.",
                "commit": commit,
                "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "date": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                "command": "python tools/eval_ocr.py " + ref + f" --tiers {tier} --every {a.every}",
            }
            print(json.dumps(row), flush=True)
            with a.out.open("a") as f:
                f.write(json.dumps(row) + "\n")
            del m
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
