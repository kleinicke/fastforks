"""COCO val2017 accuracy of the detection and promptable-segmentation models, per tier, on the same images.

    FASTFORKS_KERNEL_PATH=build/kernels python tools/eval_coco.py run --task detection --every 10 --budget 140 \
        --models mask-rcnn-r50-fpn-3x-coco --tiers portable,max --out raw/

    python tools/eval_coco.py summarize --out raw/        # mAP / mIoU table from the raw files

Needs `pycocotools` and `scipy` (not project dependencies; `uv pip install pycocotools scipy` in the dev venv).

Images: `val2017/*.jpg` sorted by file name (= sorted image ids), every `--every`-th (default 10: 500 images); they are
processed in order and the run resumes where the last one stopped (`--budget` seconds per invocation fits one GPU lock).
Each tier and model writes `<out>/<task>__<model>__<tier>.jsonl` (progress rows: images, per-image ms, peak MiB) and
`.dets.json` / `.ious.json` (raw detections / per-instance IoUs, appended per chunk).

Pose (`--task pose`, `person_keypoints_val2017.json`): top-down on the GT person boxes (non-crowd, at least one
labelled keypoint) in one call per image; the 17 COCO body keypoints (the first 17 of a whole-body model) with their
scores as visibility, the mean of the 17 keypoint scores as the person score, to `COCOeval` (keypoints, OKS). Not the
mmpose `CocoMetric` ranking (box score x mean of the keypoint scores above 0.2, then OKS-NMS at 0.9) and no flip test,
so the AP is not the papers' number even on the same boxes; GT boxes give higher AP than the detector boxes of the
papers' headline numbers. Bottom-up models (RTMO) instead run on the image without GT boxes, including images
without labelled people, and are ranked by their predicted person scores after their own NMS. Timing is the call
per image (all its people).

Whole body (`--task wholebody`, `coco_wholebody_val_v1.0.json`, DWPose / RTMW): the same boxes and call, all 133
keypoints scored as mmpose's `CocoWholeBodyMetric`: OKS AP of the body (17), feet (6), face (68), left and right hand
(21 each) and all 133 points together, each with the COCO-WholeBody sigmas and the person's area, over the people with a
labelled point in the part; one score per person, the mean of the keypoint scores above 0.2. `hands` is the mean of
the two hand APs, as the papers report it. The papers use detector boxes and the flip test, this does not.

Detection: the model's own call on the RGB uint8 image; boxes (and for Mask R-CNN the pasted masks) of the top 100
detections go to pycocotools `COCOeval` (bbox, and segm for masks); the 80 classes map to the 91 COCO category ids by
name. A one-class detector (the RTMDet person detectors) gets the box AP of its class alone (`person_ap`, dataset
`...-person`), on the same images.
Promptable segmentation (SAM / SAM 2 point prompts): one point per non-crowd GT instance with area >= 1 px, the
interior point farthest from the mask border (Euclidean distance transform on the mask padded by one zero pixel; first
maximum in row-major order); label 1. One call per image with all points as separate prompts. IoU against the GT mask of
(a) the candidate with the best predicted `iou_scores` of the three (`multimask_output=True`) and (b) the single mask
(`multimask_output=False`); mIoU = mean over instances. Timing is per image (detection: the call; SAM: embedding and
prompt call), synchronised, after one untimed warm-up image. Memory: peak allocated / reserved since model build.
Concept segmentation (SAM 3): per image the image embedding once, then one text prompt per COCO category with a
non-crowd GT instance in the image (its COCO name), threshold 0.5 (the default); the top 100 instances per prompt with
boxes and masks go to `COCOeval` (bbox, segm) under that category; timing = embedding + all prompts of the image.

Tiers: fastforks `portable32` (portable, float32), `portable`, `kernels` (card default dtype); the authors' code
(`tools/_original_coco.py`, run in the family's venv) `upstream` (fp32), `upstream16` (the authors' option, else
autocast float16), `upstreamhalf` (`.half()`). Each raw record carries `mode`, `dtype`, `how`.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from _data import DATA
from _prefetch import prefetch

CONCEPT_THRESHOLD = 0.5  # SAM 3's default (fastforks CONCEPT_THRESHOLD, transformers' post-processing example)
# COCO-WholeBody: annotation key, points and OKS sigmas of each part, in keypoint order (mmpose coco_wholebody.py)
_HAND_SIGMAS = (0.029, 0.022, 0.035, 0.037, 0.047, 0.026, 0.025, 0.024, 0.035, 0.018, 0.024,
                0.022, 0.026, 0.017, 0.021, 0.021, 0.032, 0.02, 0.019, 0.022, 0.031)  # fmt: skip
WHOLEBODY = {
    "body": ("keypoints", (0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072,
                           0.062, 0.062, 0.107, 0.107, 0.087, 0.087, 0.089, 0.089)),
    "foot": ("foot_kpts", (0.068, 0.066, 0.066, 0.092, 0.094, 0.094)),
    "face": ("face_kpts", (0.042, 0.043, 0.044, 0.043, 0.040, 0.035, 0.031, 0.025, 0.020, 0.023, 0.029, 0.032, 0.037,
                           0.038, 0.043, 0.041, 0.045, 0.013, 0.012, 0.011, 0.011, 0.012, 0.012, 0.011, 0.011, 0.013,
                           0.015, 0.009, 0.007, 0.007, 0.007, 0.012, 0.009, 0.008, 0.016, 0.010, 0.017, 0.011, 0.009,
                           0.011, 0.009, 0.007, 0.013, 0.008, 0.011, 0.012, 0.010, 0.034, 0.008, 0.008, 0.009, 0.008,
                           0.008, 0.007, 0.010, 0.008, 0.009, 0.009, 0.009, 0.007, 0.007, 0.008, 0.011, 0.008, 0.008,
                           0.008, 0.01, 0.008)),
    "lefthand": ("lefthand_kpts", _HAND_SIGMAS),
    "righthand": ("righthand_kpts", _HAND_SIGMAS),
}  # fmt: skip
WHOLEBODY_K = 133
KEYPOINT_THR = 0.2  # mmpose's keypoint_score_thr of the person score
MIN_LEFT_S = 20  # seconds of budget below which no new model is started
COCO = str(DATA / "coco")


def _images(every: int) -> list[Path]:
    return sorted((Path(COCO) / "val2017").glob("*.jpg"))[::every]


def _load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def _gt(task: str = "detection") -> Any:  # noqa: ANN401 - pycocotools.coco.COCO
    from pycocotools.coco import COCO as Coco  # noqa: PLC0415, N811

    name = {"pose": "person_keypoints_val2017", "wholebody": "coco_wholebody_val_v1.0"}.get(task, "instances_val2017")
    return Coco(f"{COCO}/annotations/{name}.json")


def _f(stem: Path, ext: str) -> Path:
    """`stem` + `ext` (model ids contain dots, so no `with_suffix`)."""
    return stem.parent / (stem.name + ext)


def _done(stem: Path) -> int:
    f = _f(stem, ".jsonl")
    if not f.exists():
        return 0
    rows = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines()]
    return max((r["stop"] for r in rows if "stop" in r), default=0)


def _point(mask: np.ndarray) -> tuple[float, float]:
    """The interior point farthest from the mask border: first maximum of the distance transform (x, y)."""
    from scipy.ndimage import distance_transform_edt  # noqa: PLC0415

    d = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(d)), d.shape)
    return float(x), float(y)


def _point_inputs(
    coco: Any,  # noqa: ANN401
    path: Path,
) -> tuple[int, np.ndarray, list[int], list[np.ndarray], list[tuple[float, float]]]:
    """Decode the image and prepare its nonempty point prompts on the CPU."""
    iid = int(path.stem)
    ids, masks, points = [], [], []
    for ann in coco.loadAnns(coco.getAnnIds(imgIds=iid, iscrowd=False)):
        if ann["area"] > 0:
            mask = coco.annToMask(ann).astype(bool)
            if mask.any():
                ids.append(ann["id"])
                masks.append(mask)
                points.append(_point(mask))
    return iid, _load_rgb(path), ids, masks, points


def _sync() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


def _load(task: str, ref: str, tier: str) -> Any:  # noqa: ANN401 - a model of either task
    if tier.startswith("upstream"):  # the authors' code (tools/_original_coco.py), run in the family's venv
        import _original_coco  # noqa: PLC0415

        return _original_coco.load(task, ref, tier)
    import fastforks.detection as det  # noqa: PLC0415
    import fastforks.pose as pos  # noqa: PLC0415
    import fastforks.promptable_segmentation as seg  # noqa: PLC0415

    mode, dtype = ("portable", "float32") if tier == "portable32" else (tier, None)
    if task in ("pose", "wholebody"):
        # DETR OKS evaluation keeps the top 100 query/class pairs, then only the person class.
        # Public inference defaults to threshold 0.5.
        opts = {"score_threshold": 0.0} if ref.startswith("rf-detr-keypoint") else None
        return pos.load(ref, mode=mode, device="cuda", dtype=dtype, **(opts or {}))

    # RT-DETRv2 / D-FINE / LW-DETR mAP: the official postprocessor (all queries, no threshold); defaults: 0.05 / 100
    all300 = ref.startswith(
        ("rtdetrv2", "dfine", "deim", "rf-detr", "owlv2", "grounding-dino", "mm-grounding-dino", "llmdet", "lw-detr")
    )
    opts = {"score_threshold": 0.0, "max_detections": 300} if all300 else None
    if ref.startswith("rtmdet") and ref.endswith("-coco"):  # the reference configs' COCO test settings
        opts = {"score_threshold": 0.001, "max_detections": 300}
    if ref.startswith("yolox"):  # the reference's COCO evaluator: test_conf 0.01, every box after NMS
        opts = {"score_threshold": 0.01, "max_detections": 1000}
    return (det if task == "detection" else seg).load(ref, mode=mode, device="cuda", **(opts or {}), dtype=dtype)


def _cat_map(model: Any, coco: Any) -> list[int]:  # noqa: ANN401
    ids = {c["name"]: c["id"] for c in coco.loadCats(coco.getCatIds())}
    return [ids[n] for n in model.class_names]


def _detect(model: Any, coco: Any, files: list[Path], rec: dict[str, Any]) -> tuple[list[dict[str, Any]], list[float]]:  # noqa: ANN401
    from pycocotools import mask as mu  # noqa: PLC0415

    cats = _cat_map(model, coco)
    dets, ms = [], []
    for iid, img in prefetch(lambda f: (int(f.stem), _load_rgb(f)), files, workers=2):
        t = _sync()
        r = model(img)
        ms.append(1e3 * (_sync() - t))
        k = min(100, len(r.scores))
        b = r.boxes[:k].cpu().numpy()
        s, lab = r.scores[:k].cpu().numpy(), r.labels[:k].cpu().numpy()
        rles = None
        if r.masks is not None:
            m = r.masks[:k].cpu().numpy().astype(np.uint8)
            rles = mu.encode(np.asfortranarray(m.transpose(1, 2, 0)))
        for i in range(k):
            d = {
                "image_id": iid,
                "category_id": cats[int(lab[i])],
                "bbox": [float(b[i, 0]), float(b[i, 1]), float(b[i, 2] - b[i, 0]), float(b[i, 3] - b[i, 1])],
                "score": float(s[i]),
            }
            if rles is not None:
                d["segmentation"] = {"size": rles[i]["size"], "counts": rles[i]["counts"].decode()}
            dets.append(d)
    rec["masks"] = bool(dets and "segmentation" in dets[0])
    rec["only"] = model.class_names[0] if len(cats) == 1 else None  # a one-class detector: AP of that class alone
    return dets, ms


# Goliath-308 index of each COCO keypoint (the wrists are the last joints of the hand sets: left 62, right 41)
GOLIATH_K = 308  # Goliath keypoints
GOLIATH_COCO = [0, 1, 2, 3, 4, 5, 6, 7, 8, 62, 41, 9, 10, 11, 12, 13, 14]


def person_scores(ks: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Person score of mmpose: the mean of the keypoint scores above `KEYPOINT_THR` (`ks` [people, points]).

    `scale`: the card's `score_scale`; mmpose compares the scores before it.
    """
    ok = ks > KEYPOINT_THR * scale
    return (ks * ok).sum(1) / ok.sum(1).clip(1)


def _pose(
    model: Any,  # noqa: ANN401
    coco: Any,  # noqa: ANN401
    files: list[Path],
    rec: dict[str, Any],
    *,
    whole: bool = False,
) -> tuple[list[dict[str, Any]], list[float]]:
    """Evaluate top-down GT-box or bottom-up pose: the 17 COCO body keypoints, or all 133 (`whole`)."""
    dets, ms = [], []
    rec["pose_gt_boxes"] = getattr(model, "needs_boxes", True)
    if rec.get("model", "").startswith("rf-detr-keypoint"):
        rec["pose_protocol"] = (
            "all images; top 100 query/class pairs, person class only; score_threshold=0; no NMS; "
            "uncertainty-fused person score (trace_alpha=0.2), joint confidence=findability"
        )

    def inputs(f: Path) -> tuple[int, np.ndarray, np.ndarray] | None:
        iid = int(f.stem)
        anns = [a for a in coco.loadAnns(coco.getAnnIds(imgIds=iid, iscrowd=False)) if a["num_keypoints"] > 0]
        if not anns and rec["pose_gt_boxes"]:
            return None
        boxes = np.array([[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
                          for a in anns], dtype=np.float32)  # fmt: skip
        return iid, _load_rgb(f), boxes

    for sample in prefetch(inputs, files, workers=2):
        if sample is None:
            continue
        iid, img, boxes = sample
        t = _sync()
        r = model(img, boxes=boxes) if rec["pose_gt_boxes"] else model(img)
        ms.append(1e3 * (_sync() - t))
        # whole-body models: the body keypoints come first (Goliath-308: mapped)
        sel = GOLIATH_COCO if r.keypoints.shape[1] == GOLIATH_K else slice(17)
        if whole:
            if r.keypoints.shape[1] != WHOLEBODY_K:
                msg = f"{r.keypoints.shape[1]} keypoints, not the {WHOLEBODY_K} of COCO-WholeBody"
                raise ValueError(msg)
            sel = slice(None)
        kp = np.asarray(r.keypoints.float().cpu())[:, sel]
        ks = np.asarray(r.keypoint_scores.float().cpu())[:, sel]
        if whole:
            scores = person_scores(ks, model.variant.params.get("score_scale", 1.0))
        else:
            scores = ks.mean(axis=1) if rec["pose_gt_boxes"] else np.asarray(r.scores.float().cpu())
        for i in range(len(kp)):
            k = np.concatenate([kp[i], ks[i, :, None]], 1)
            dets.append({"image_id": iid, "category_id": 1, "keypoints": [round(float(x), 4) for x in k.ravel()],
                         "score": float(scores[i])})  # fmt: skip
    rec["people"] = len(dets) + rec.get("people", 0)
    return dets, ms


def _concept(model: Any, coco: Any, files: list[Path], rec: dict[str, Any]) -> tuple[list[dict[str, Any]], list[float]]:  # noqa: ANN401
    """SAM 3: one text prompt per COCO category present in the image (its name), card threshold; boxes + masks."""
    from pycocotools import mask as mu  # noqa: PLC0415

    names = {c["id"]: c["name"] for c in coco.loadCats(coco.getCatIds())}
    dets, ms = [], []

    def inputs(f: Path) -> tuple[int, np.ndarray, list[int]]:
        iid = int(f.stem)
        cats = sorted({a["category_id"] for a in coco.loadAnns(coco.getAnnIds(imgIds=iid, iscrowd=False))})
        return iid, _load_rgb(f), cats

    for iid, img, cats in prefetch(inputs, files, workers=2):
        t0 = _sync()
        emb = model.get_image_embeddings(img)
        t1 = _sync()
        tp = 0.0
        for c in cats:
            t2 = _sync()
            r = model(emb, text=names[c], score_threshold=CONCEPT_THRESHOLD)
            tp += _sync() - t2
            k = min(100, len(r.scores))
            b, s = r.boxes[:k].float().cpu().numpy(), r.scores[:k].float().cpu().numpy()
            m = r.masks[:k].cpu().numpy().astype(np.uint8)
            rles = mu.encode(np.asfortranarray(m.transpose(1, 2, 0))) if k else []
            for i in range(k):
                dets.append({  # noqa: PERF401
                    "image_id": iid, "category_id": c, "score": float(s[i]),
                    "bbox": [float(b[i, 0]), float(b[i, 1]), float(b[i, 2] - b[i, 0]), float(b[i, 3] - b[i, 1])],
                    "segmentation": {"size": rles[i]["size"], "counts": rles[i]["counts"].decode()},
                })  # fmt: skip
        ms.append([1e3 * (t1 - t0), 1e3 * tp, len(cats)])
    rec["masks"] = True
    rec["concept"] = True
    return dets, ms


def _prompt(model: Any, coco: Any, files: list[Path], rec: dict[str, Any]) -> tuple[list[dict[str, Any]], list[float]]:  # noqa: ANN401
    if "text" in model.prompts:
        return _concept(model, coco, files, rec)
    if "points" not in model.prompts:
        rec["skipped"] = f"no point prompts (takes {sorted(model.prompts)})"
        return [], []
    rows, ms = [], []
    for iid, img, ids, gts, points in prefetch(partial(_point_inputs, coco), files):
        t0 = _sync()
        emb = model.get_image_embeddings(img)
        t1 = _sync()
        if not gts:
            ms.append([1e3 * (t1 - t0), 0.0])
            continue
        pts = torch.tensor(points)[:, None]  # [P, 1, 2]
        lab = torch.ones(len(gts), 1)
        t2 = _sync()
        multi = model(emb, input_points=pts, input_labels=lab, multimask_output=True)
        t3 = _sync()
        single = model(emb, input_points=pts, input_labels=lab, multimask_output=False)
        t4 = _sync()
        ms.append([1e3 * (t1 - t0), 1e3 * (t3 - t2)])
        g = torch.from_numpy(np.stack(gts)).cuda()
        best = multi.iou_scores.argmax(1)
        pm = multi.masks[torch.arange(len(gts)), best]
        sm = single.masks[:, 0]
        for name, m in (("best", pm), ("single", sm)):
            inter = (m & g).flatten(1).sum(1).float()
            union = (m | g).flatten(1).sum(1).float()
            for j, v in enumerate((inter / union.clamp(min=1)).tolist()):
                rows.append({"image_id": iid, "ann": ids[j], "kind": name, "iou": v})
        del t4
    return rows, ms


def _run(a: argparse.Namespace, ref: str, tier: str) -> bool:  # noqa: PLR0915
    """Process images of one model and tier until the budget is spent; True if all images are done."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"{a.task}__{ref}__{tier}"
    files = _images(a.every)
    start = _done(stem)
    if start >= len(files):
        return True
    deadline = time.perf_counter() + a.budget
    coco = _gt(a.task)
    rec: dict[str, Any] = {"model": ref, "tier": tier, "task": a.task, "every": a.every}
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    try:
        model = _load(a.task, ref, tier)
    except Exception as e:  # noqa: BLE001 - recorded; the queue goes on
        rec.update(stop=len(files), error=f"{type(e).__name__}: {str(e)[:300]}")
        _append(stem, rec)
        return True
    rec["backend"] = f"{model.backend}"
    be = model.backend
    rec["mode"] = "upstream" if tier.startswith("upstream") else be.mode
    rec["dtype"] = str(be.dtype).removeprefix("torch.")
    rec["how"] = getattr(be, "how", None)
    rec["build_s"] = round(time.perf_counter() - t0, 1)
    fn = {"detection": _detect, "pose": _pose, "wholebody": partial(_pose, whole=True)}.get(a.task, _prompt)
    if start == 0:  # warm-up on the first image, untimed
        try:
            fn(model, coco, files[:1], {})
        except Exception as e:  # noqa: BLE001
            rec.update(stop=len(files), error=f"{type(e).__name__}: {str(e)[:300]}")
            _append(stem, rec)
            return True
    pos, items, times = start, [], []
    while pos < len(files) and time.perf_counter() < deadline:
        try:
            r, ms = fn(model, coco, files[pos : pos + a.step], rec)
        except Exception as e:  # noqa: BLE001
            rec.update(stop=len(files), error=f"{type(e).__name__}: {str(e)[:300]}")
            _append(stem, rec)
            return True
        if "skipped" in rec:
            rec["stop"] = len(files)
            _append(stem, rec)
            return True
        items += r
        times += ms
        pos += a.step
    pos = min(pos, len(files))
    rec.update(
        start=start,
        stop=pos,
        images=pos - start,
        ms=[round(m, 3) if not isinstance(m, list) else [round(x, 3) for x in m] for m in times],
        alloc_mb=torch.cuda.max_memory_allocated() >> 20,
        res_mb=torch.cuda.max_memory_reserved() >> 20,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        commit=subprocess.run(
            ["git", "-C", str(Path(__file__).parent.parent), "log", "-1", "--format=%h", "--", "src"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip(),
        date=time.strftime("%Y-%m-%d %H:%M"),
        command=" ".join(["python", *sys.argv]),
    )
    ext = ".dets.json" if a.task in ("detection", "pose", "wholebody") or rec.get("concept") else ".ious.json"
    f = _f(stem, ext)
    f.write_text(
        json.dumps((json.loads(f.read_text(encoding="utf-8")) if f.exists() else []) + items), encoding="utf-8"
    )
    _append(stem, rec)
    print(json.dumps({k: v for k, v in rec.items() if k != "ms"}), flush=True)
    return pos >= len(files)


def _append(stem: Path, rec: dict[str, Any]) -> None:
    with _f(stem, ".jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def _coco_map(  # noqa: PLR0913 - the options
    coco: Any,  # noqa: ANN401
    dets: list[dict[str, Any]],
    kind: str,
    ids: list[int],
    only: str = "",
    *,
    sigmas: tuple[float, ...] = (),
) -> float:
    """COCO AP (0.50:0.95, in %) over the images `ids`; `only`: of that one category (else the mean over all).

    `sigmas`: of the keypoints, if they are not the 17 COCO ones.
    """
    from pycocotools.cocoeval import COCOeval  # noqa: PLC0415

    if not dets:
        return 0.0
    ev = COCOeval(coco, coco.loadRes(dets), kind)
    ev.params.imgIds = ids
    if only:
        ev.params.catIds = coco.getCatIds(catNms=[only])
    if sigmas:
        ev.params.kpt_oks_sigmas = np.array(sigmas)
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return round(100 * float(ev.stats[0]), 2)


def wholebody_ap(gt: dict[str, Any], dets: list[dict[str, Any]], ids: list[int]) -> dict[str, float]:
    """OKS AP (%) of each `WHOLEBODY` part and of all 133 points (`whole`); `gt` = the COCO-WholeBody annotations."""
    from pycocotools.coco import COCO as Coco  # noqa: PLC0415, N811

    def ap(keys: list[str], sigmas: tuple[float, ...], first: int) -> float:
        anns = []
        for a in gt["annotations"]:
            k = [x for key in keys for x in a[key]]
            anns.append({n: a[n] for n in ("id", "image_id", "category_id", "bbox", "area", "iscrowd")}
                        | {"keypoints": k, "num_keypoints": sum(v > 0 for v in k[2::3])})  # fmt: skip
        coco = Coco()
        coco.dataset = {"images": gt["images"], "categories": gt["categories"], "annotations": anns}
        coco.createIndex()
        part = slice(3 * first, 3 * (first + len(sigmas)))
        return _coco_map(coco, [d | {"keypoints": d["keypoints"][part]} for d in dets], "keypoints", ids, sigmas=sigmas)

    out, first = {}, 0
    for name, (key, sigmas) in WHOLEBODY.items():
        out[name] = ap([key], sigmas, first)
        first += len(sigmas)
    out["whole"] = ap([k for k, _ in WHOLEBODY.values()], tuple(x for _, s in WHOLEBODY.values() for x in s), 0)
    out["hands"] = round((out["lefthand"] + out["righthand"]) / 2, 2)
    return out


def _pose_metrics(task: str, gt: Any, dets: list[dict[str, Any]], ids: list[int], source: str) -> tuple[dict, str]:  # noqa: ANN401
    """The metrics of a pose or whole-body run and their text for the table."""
    if task == "wholebody":
        met = {f"{k}_ap": v for k, v in wholebody_ap(gt.dataset, dets, ids).items()}
        return met, ", ".join(f"{k} {v}" for k, v in met.items())
    ap = _coco_map(gt, dets, "keypoints", ids)
    return {"keypoint_ap": ap}, f"keypoint AP {ap} ({source}, {len(dets)} people)"


def _dataset(task: str, every: int, *, gt_boxes: bool) -> str:
    """The docs/data dataset key of a run."""
    if task == "wholebody":
        return f"coco-wholebody-val-every{every}-gtbox"
    suffix = ("-keypoints-gtbox" if gt_boxes else "-keypoints") if task == "pose" else ""
    return f"coco-val2017-every{every}{suffix}"


def _summarize(a: argparse.Namespace) -> None:  # noqa: PLR0915 - one branch per task
    out = Path(a.out)
    cocos = {}
    lines = ["| task | model | tier | metric | ms/image | MiB alloc / reserved | images |", "|---" * 7 + "|"]
    docs = []
    for jl in sorted(out.glob("*.jsonl")):
        rows = [json.loads(x) for x in jl.read_text(encoding="utf-8").splitlines()]
        stem = jl.parent / jl.name.removesuffix(".jsonl")
        task, ref, tier = stem.name.split("__")
        coco = cocos.setdefault(task, _gt(task))
        last = rows[-1]
        every = rows[0].get("every", a.every)  # the run's stride (a summarize --every of another run halved the mAP)
        ids = [int(f.stem) for f in _images(every)]
        mode = {
            "upstream16": "upstream-fp16",
            "upstreamac": "upstream-fp16",
            "upstreamhalf": "upstreamhalf",
            "upstreambf16": "upstreamhalf",
        }.get(tier, last.get("mode", tier))
        row: dict[str, Any] = {"ref": ref, "task": "pose" if task == "wholebody" else task, "tier": tier, "mode": mode,
                               "dtype": last.get("dtype"), "how": last.get("how"),
                               "dataset": _dataset(task, every, gt_boxes=last.get("pose_gt_boxes", True))}  # fmt: skip
        if last.get("pose_protocol"):
            row["protocol"] = last["pose_protocol"]
        if err := next((r for r in rows if "error" in r or "skipped" in r), None):
            lines.append(f"| {task} | {ref} | {tier} | skipped: {err.get('error') or err['skipped']} | | | |")
            docs.append(row | {"error": err.get("error") or err["skipped"], "date": err.get("date")})
            continue
        n = sum(r["images"] for r in rows)
        ms = [m for r in rows for m in r["ms"]]
        alloc, res = max(r["alloc_mb"] for r in rows), max(r["res_mb"] for r in rows)
        met: dict[str, Any] = {}
        if task in ("pose", "wholebody"):
            dets = json.loads(_f(stem, ".dets.json").read_text(encoding="utf-8"))
            box_source = "GT boxes" if last.get("pose_gt_boxes", True) else "predicted people"
            met, metric = _pose_metrics(task, coco, dets, ids, box_source)
            t = f"{statistics.median(ms):.1f}"
            tm = {"ms": round(statistics.median(ms), 2)}
        elif task == "detection" or rows[0].get("concept"):
            dets = json.loads(_f(stem, ".dets.json").read_text(encoding="utf-8"))
            if only := rows[0].get("only"):  # a one-class detector (RTMDet person): the box AP of its class
                row["dataset"] += f"-{only}"
                met[f"{only}_ap"] = _coco_map(coco, dets, "bbox", ids, only)
                metric = f"{only} box AP {met[f'{only}_ap']}"
            else:
                met["box_map"] = _coco_map(coco, dets, "bbox", ids)
                metric = f"box mAP {met['box_map']}"
            if rows[0].get("masks"):
                met["mask_map"] = _coco_map(coco, dets, "segm", ids)
                metric += f", mask mAP {met['mask_map']}"
            if rows[0].get("concept"):
                met["prompts"] = int(sum(m[2] for m in ms))
                t = f"{statistics.median(m[0] for m in ms):.1f} embed + {statistics.median(m[1] for m in ms):.1f} prompts"  # noqa: E501
                tm = {"ms_embed": round(statistics.median(m[0] for m in ms), 2),
                      "ms_prompts": round(statistics.median(m[1] for m in ms), 2)}  # fmt: skip
            else:
                t = f"{statistics.median(ms):.1f}"
                tm = {"ms": round(statistics.median(ms), 2)}
        else:
            ious = json.loads(_f(stem, ".ious.json").read_text(encoding="utf-8"))
            mi = {k: 100 * float(np.mean([r["iou"] for r in ious if r["kind"] == k])) for k in ("best", "single")}
            cnt = sum(r["kind"] == "best" for r in ious)
            met = {"miou_best": round(mi["best"], 2), "miou_single": round(mi["single"], 2), "instances": cnt}
            metric = f"mIoU best-of-3 {mi['best']:.2f}, single {mi['single']:.2f} ({cnt} instances)"
            t = f"{statistics.median(m[0] for m in ms):.1f} embed + {statistics.median(m[1] for m in ms):.1f} prompts"
            tm = {"ms_embed": round(statistics.median(m[0] for m in ms), 2),
                  "ms_prompts": round(statistics.median(m[1] for m in ms), 2)}  # fmt: skip
        lines.append(f"| {task} | {ref} | {tier} | {metric} | {t} | {alloc} / {res} | {n} |")
        docs.append(row | {"n": n, "metrics": met, **tm, "peak_alloc_mb": alloc, "peak_reserved_mb": res,
                           "backend": last.get("backend"), "build_s": rows[0].get("build_s")}
                    | {k: last.get(k) for k in ("commit", "gpu", "torch", "date", "command")})  # fmt: skip
    print("\n".join(lines))
    if a.rows:
        Path(a.rows).write_text("".join(json.dumps(d) + "\n" for d in docs), encoding="utf-8")


def main() -> None:
    """Command line entry."""
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summarize"])
    ap.add_argument(
        "--task", choices=["detection", "promptable_segmentation", "pose", "wholebody"], default="detection"
    )
    ap.add_argument("--models", default="")
    ap.add_argument("--tiers", default="portable,max")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--step", type=int, default=5, help="images between budget checks")
    ap.add_argument("--budget", type=float, default=140.0, help="seconds per invocation (all models and tiers)")
    ap.add_argument("--per-run", type=float, default=1e9, help="seconds per model and tier (a pilot's probe)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", default="", help="summarize: also write one jsonl row per raw file here")
    a = ap.parse_args()
    if a.cmd == "summarize":
        _summarize(a)
        return
    t0 = time.perf_counter()
    todo = False
    for ref in a.models.split(","):
        for tier in a.tiers.split(","):
            left = a.budget - (time.perf_counter() - t0)
            if left < MIN_LEFT_S:
                todo = True
                continue
            b = argparse.Namespace(**{**vars(a), "budget": min(left, a.per_run)})
            todo |= not _run(b, ref, tier)
    sys.exit(3 if todo else 0)


if __name__ == "__main__":
    main()
