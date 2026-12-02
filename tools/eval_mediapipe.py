# ruff: noqa: ANN401, E501, PLR2004, PLW1510
"""Landmark accuracy of the MediaPipe Face and Hand Landmarkers (fastforks portable / kernels vs Google's Tasks runtime).

    ours:      python tools/eval_mediapipe.py face|hand --tiers portable32,portable,kernels --out OUT
    original:  ref-venvs/mediapipe/bin/python tools/eval_mediapipe.py face|hand --tiers upstream --out OUT
               (FF_MEDIAPIPE_DIR = the folder with face_landmarker.task / hand_landmarker.task, CPU XNNPACK)

`face`: LaPa test (2,000 images, 106 annotated landmarks). MediaPipe's 478 landmarks have no 106-point layout, so six
anchors that exist in both are scored: outer / inner eye corners and mouth corners (LaPa 66, 70, 75, 79, 84, 90 against
MediaPipe 33, 133, 362, 263, 61, 291). `nme` = mean anchor error / distance between the two outer eye corners
(LaPa 66, 79), %; the face detected closest to the annotated face centre is scored; `found` = % of images with a face.

`hand`: COCO-WholeBody val2017, every annotated hand with all 21 keypoints labelled (v > 0) and a box of at least 64 px
(`FASTFORKS_DATA/coco`). The image goes in whole; each ground-truth hand is matched to the nearest detected hand
(wrist distance < the box's longer side). `nme` = mean keypoint error / the box's longer side, %; `pck10` = % of
keypoints within 10 % of it; `found` = % of ground-truth hands matched.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("FASTFORKS_DATA", "~/.cache/fastforks/data")).expanduser()
TIERS = {
    "upstream": ("upstream", None, "float16 weights, CPU XNNPACK"),
    "portable32": ("portable", "float32", None),
    "portable": ("portable", None, None),
    "kernels": ("kernels", None, None),
}
LAPA = [66, 70, 75, 79, 84, 90]
MP_FACE = [33, 133, 362, 263, 61, 291]


def lapa_items() -> list[tuple[Path, np.ndarray]]:
    root = DATA / "pose" / "lapa" / "LaPa" / "test"
    out = []
    for p in sorted((root / "images").glob("*.jpg")):
        lm = np.loadtxt(root / "landmarks" / f"{p.stem}.txt", skiprows=1)
        out.append((p, lm))
    return out


def hand_items() -> list[tuple[str, list[np.ndarray]]]:
    d = json.loads((DATA / "coco" / "annotations" / "coco_wholebody_val_v1.0.json").read_text())
    files = {i["id"]: i["file_name"] for i in d["images"]}
    per: dict[int, list[np.ndarray]] = {}
    for a in d["annotations"]:
        for side in ("left", "right"):
            if not a[f"{side}hand_valid"] or max(a[f"{side}hand_box"][2:]) < 64:
                continue
            k = np.asarray(a[f"{side}hand_kpts"], float).reshape(21, 3)
            if (k[:, 2] > 0).all():
                per.setdefault(a["image_id"], []).append(k)
    return [(files[i], per[i]) for i in sorted(per)]


def make_predict(tier: str, kind: str) -> Any:
    name = f"mediapipe-{kind}-landmarker"
    if tier == "upstream":
        import mediapipe as mp  # noqa: PLC0415  # ty: ignore[unresolved-import]
        from mediapipe.tasks import python as mpt  # noqa: PLC0415  # ty: ignore[unresolved-import]
        from mediapipe.tasks.python import vision  # noqa: PLC0415  # ty: ignore[unresolved-import]

        task = Path(os.environ["FF_MEDIAPIPE_DIR"]) / f"{kind}_landmarker.task"
        if kind == "face":
            opts = vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=str(task)), num_faces=5)
            lm = vision.FaceLandmarker.create_from_options(opts)
            get = lambda r: [np.array([[p.x, p.y] for p in f]) for f in r.face_landmarks]  # noqa: E731
        else:
            opts = vision.HandLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=str(task)), num_hands=10)
            lm = vision.HandLandmarker.create_from_options(opts)
            get = lambda r: [np.array([[p.x, p.y] for p in f]) for f in r.hand_landmarks]  # noqa: E731

        def call(rgb: np.ndarray) -> list[np.ndarray]:
            h, w = rgb.shape[:2]
            res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
            return [k * [w, h] for k in get(res)]

        return call
    import torch  # noqa: PLC0415

    from fastforks import pose  # noqa: PLC0415

    mode, dtype, _ = TIERS[tier]
    m = pose.load(name, mode=mode, device="cuda", **({"dtype": getattr(torch, dtype)} if dtype else {}))

    def call(rgb: np.ndarray) -> list[np.ndarray]:
        x = torch.from_numpy(rgb).cuda().permute(2, 0, 1).contiguous()
        return [k[:, :2].float().cpu().numpy() for k in m(x).keypoints]

    return call


def score_face(call: Any, items: list[Any], sync: Any) -> dict[str, Any]:
    errs, found, ts = [], 0, []
    for p, gt in items:
        rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        sync()
        t = time.perf_counter()
        dets = call(rgb)
        sync()
        ts.append(time.perf_counter() - t)
        if not dets:
            continue
        c = gt.mean(0)
        k = min(dets, key=lambda d: np.linalg.norm(d[MP_FACE].mean(0) - c))
        if np.linalg.norm(k[MP_FACE].mean(0) - c) > np.linalg.norm(gt[66] - gt[79]) * 2:
            continue
        found += 1
        iod = np.linalg.norm(gt[66] - gt[79])
        errs.append(np.linalg.norm(k[MP_FACE] - gt[LAPA], axis=1).mean() / iod * 100)
    n = len(items)
    return {"nme": round(float(np.mean(errs)), 4), "found": round(100 * found / n, 2)} | {"_ms": ts, "_n": n}


def score_hand(call: Any, items: list[Any], sync: Any) -> dict[str, Any]:
    nme, pck, matched, total, ts = [], [], 0, 0, []
    for f, gts in items:
        rgb = cv2.cvtColor(cv2.imread(str(DATA / "coco" / "val2017" / f)), cv2.COLOR_BGR2RGB)
        sync()
        t = time.perf_counter()
        dets = call(rgb)
        sync()
        ts.append(time.perf_counter() - t)
        for g in gts:
            total += 1
            size = max(np.ptp(g[:, 0]), np.ptp(g[:, 1]))
            if not dets:
                continue
            k = min(dets, key=lambda d: np.linalg.norm(d[0] - g[0, :2]))
            if np.linalg.norm(k[0] - g[0, :2]) > size:
                continue
            matched += 1
            e = np.linalg.norm(k - g[:, :2], axis=1) / size
            nme.append(e.mean() * 100)
            pck.append((e < 0.1).mean() * 100)
    return {"nme": round(float(np.mean(nme)), 3), "pck10": round(float(np.mean(pck)), 2),
            "found": round(100 * matched / total, 2)} | {"_ms": ts, "_n": total}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["face", "hand"])
    ap.add_argument("--tiers", default="portable32,portable,kernels")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    items = (lapa_items() if a.kind == "face" else hand_items())[:: a.every]
    commit = subprocess.run(
        ["git", "log", "-1", "--format=%h", "--", "src"], capture_output=True, text=True, cwd=ROOT
    ).stdout.strip()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for tier in a.tiers.split(","):
        mode, dtype, how = TIERS[tier]
        gpu = tier != "upstream"
        if gpu:
            import torch  # noqa: PLC0415

            sync = torch.cuda.synchronize
        else:
            sync = lambda: None  # noqa: E731
        call = make_predict(tier, a.kind)
        for p in items[:3]:  # warm-up
            (score_face if a.kind == "face" else score_hand)(call, [p], sync)
        if gpu:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        res = (score_face if a.kind == "face" else score_hand)(call, items, sync)
        ms, n = res.pop("_ms"), res.pop("_n")
        row = {
            "ref": f"mediapipe-{a.kind}-landmarker", "task": "pose", "tier": tier, "mode": mode,
            "dtype": dtype or ("float16" if gpu else "float16 weights"), "how": how,
            "dataset": "lapa-test-6-anchors" if a.kind == "face" else "coco-wholebody-val-hands-64px",
            "n": n, "metrics": res, "ms_per_img": round(1e3 * statistics.median(ms), 2),
            "commit": commit, "date": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "python tools/eval_mediapipe.py " + " ".join(sys.argv[1:]),
        }  # fmt: skip
        if gpu:
            row |= {"peak_alloc_mb": int(torch.cuda.max_memory_allocated() / 2**20),
                    "peak_reserved_mb": int(torch.cuda.max_memory_reserved() / 2**20),
                    "gpu": torch.cuda.get_device_name(), "torch": torch.__version__}  # fmt: skip
        else:
            row |= {
                "gpu": "CPU (XNNPACK)",
                "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
            }
        print(json.dumps(row), flush=True)
        with a.out.open("a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
