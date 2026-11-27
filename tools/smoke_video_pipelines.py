"""Real-model smoke runs of the tracked video pipelines (one pipeline per call, one JSON line per case on stdout).

    python tools/smoke_video_pipelines.py instances   # DAVIS 2017 people clips: ID switches vs the instance masks
    python tools/smoke_video_pipelines.py poses       # MOT17-09: ID switches vs gt, keypoint jitter raw vs smoothed
    python tools/smoke_video_pipelines.py anonymize   # WIDER FACE val subset: GT faces covered; DAVIS clip: video mode

Speed: the first call (incl. warm-up) and the median of 3 warm calls; peak = GPU MB allocated / reserved of the run.
ID switches: per frame the ground-truth objects matched to the outputs by IoU > 0.5 (Hungarian); a switch is a matched
object whose output id differs from its previous match (CLEAR MOT's IDSW). Jitter (no ground truth): mean |second
difference| of each tracked keypoint (score > 0.3 in three consecutive frames), divided by the person box height.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _data import DATA

IOU, SEEN, VISIBLE, COVERED = 0.5, 0.3, 0.5, 0.5  # match IoU, keypoint score, MOT gt visibility, face share
DAVIS = DATA / "davis2017" / "DAVIS"
MOT = DATA / "mot17"
WIDER = DATA / "widerface"


def _frames(folder: Path, n: int, step: int = 1) -> np.ndarray:
    return np.stack([np.asarray(Image.open(f).convert("RGB")) for f in sorted(folder.glob("*.jpg"))[: n * step : step]])


def _timed(fn: Any, reps: int = 3) -> tuple[Any, dict[str, float]]:  # noqa: ANN401
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    first = time.perf_counter() - t
    warm = []
    for _ in range(reps):
        t = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        warm.append(time.perf_counter() - t)
    stats = {
        "first_s": round(first, 3),
        "warm_s": round(statistics.median(warm), 3),
        "peak_alloc_mb": round(torch.cuda.max_memory_allocated() / 2**20),
        "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20),
    }
    return out, stats


def _id_switches(frames: list[tuple[list[int], list[int], np.ndarray]]) -> dict[str, float]:
    """`frames`: per frame (gt ids, output ids, IoU [G, O]). IDSW, recall of matched gt objects, mean matched IoU."""
    last: dict[int, int] = {}
    switches = matched = total = 0
    ious = []
    for gt_ids, out_ids, iou in frames:
        total += len(gt_ids)
        if not len(gt_ids) or not len(out_ids):
            continue
        rows, cols = linear_sum_assignment(-iou)
        for r, c in zip(rows, cols, strict=True):
            if iou[r, c] <= IOU:
                continue
            matched += 1
            ious.append(iou[r, c])
            g, o = gt_ids[r], out_ids[c]
            switches += g in last and last[g] != o
            last[g] = o
    return {
        "id_switches": switches,
        "recall": round(matched / max(total, 1), 3),
        "mean_iou": round(float(np.mean(ious)), 3),
    }


def _box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None] - inter)


def instances() -> None:
    """#11 on DAVIS 2017 clips with several people: grounding-dino-tiny + ByteTrack + sam2.1-hiera-tiny."""
    from fastforks import detection, promptable_segmentation  # noqa: PLC0415

    det, seg = detection.load("grounding-dino-tiny"), promptable_segmentation.load("sam2.1-hiera-tiny")
    for seq, n in (("india", 40), ("lindy-hop", 40)):
        clip = _frames(DAVIS / "JPEGImages" / "480p" / seq, n)
        r, stats = _timed(
            lambda c=clip: promptable_segmentation.segment_instances(c, "person", detector=det, segmenter=seg)
        )
        per = []
        for t, f in enumerate(sorted((DAVIS / "Annotations" / "480p" / seq).glob("*.png"))[:n]):
            gt = np.asarray(Image.open(f))
            gt_ids = [int(i) for i in np.unique(gt) if i]
            lab = r.labels[t].numpy()
            out_ids = [int(i) for i in np.unique(lab) if i]
            g = np.stack([gt == i for i in gt_ids]).reshape(len(gt_ids), -1)
            o = (
                np.stack([lab == i for i in out_ids]).reshape(len(out_ids), -1)
                if out_ids
                else np.zeros((0, g.shape[1]))
            )
            inter = g.astype(np.float32) @ o.T.astype(np.float32)
            union = g.sum(1)[:, None] + o.sum(1)[None] - inter
            per.append((gt_ids, out_ids, inter / np.maximum(union, 1)))
        held = sum(int(h.sum()) for h in r.held)
        print(
            json.dumps(
                {
                    "case": f"instances:{seq}",
                    "frames": n,
                    "size": list(clip.shape[1:3]),
                    "tracks": len(r.ids),
                    "held": held,
                    **_id_switches(per),
                    **stats,
                    "ms_per_frame": round(stats["warm_s"] / n * 1e3),
                }
            )
        )


def _jitter(r: Any) -> float:  # noqa: ANN401
    """Mean |p[t+1] - 2 p[t] + p[t-1]| / box height over the tracked keypoints seen in three consecutive frames."""
    tracks: dict[int, dict[int, tuple[np.ndarray, np.ndarray, float]]] = {}
    for t, (ids, boxes, kp, ks) in enumerate(zip(r.ids, r.boxes, r.keypoints, r.keypoint_scores, strict=True)):
        for i, b, p, s in zip(ids.tolist(), boxes.numpy(), kp.numpy(), ks.numpy(), strict=True):
            tracks.setdefault(i, {})[t] = (p, s, float(b[3] - b[1]))
    vals = []
    for seen in tracks.values():
        for t in seen:
            if t - 1 in seen and t + 1 in seen:
                (p0, s0, _), (p1, s1, h), (p2, s2, _) = seen[t - 1], seen[t], seen[t + 1]
                ok = (s0 > SEEN) & (s1 > SEEN) & (s2 > SEEN)
                vals.extend((np.linalg.norm(p2 - 2 * p1 + p0, axis=-1)[ok] / max(h, 1.0)).tolist())
    return float(np.mean(vals))


def poses() -> None:
    """#12 on MOT17-09 (1080p, 30 fps): rtmdet-m-person + ByteTrack + rtmpose-m + One-Euro."""
    from fastforks import detection, pose  # noqa: PLC0415

    det, est = detection.load("rtmdet-m-person"), pose.load("rtmpose-m")
    n = 90
    clip = _frames(MOT / "det" / "train" / "MOT17-09" / "img1", n)
    gt = np.loadtxt(MOT / "labels" / "train" / "MOT17-09-FRCNN" / "gt" / "gt.txt", delimiter=",")
    gt = gt[(gt[:, 6] == 1) & (gt[:, 7] == 1) & (gt[:, 8] >= VISIBLE) & (gt[:, 0] <= n)]  # pedestrians, half visible
    for cutoff in (None, 1.0):
        r, stats = _timed(lambda c=cutoff: pose.track_poses(clip, detector=det, model=est, min_cutoff=c, fps=30))
        per = []
        for t in range(n):
            g = gt[gt[:, 0] == t + 1]
            gb = np.c_[g[:, 2:4], g[:, 2:4] + g[:, 4:6]]
            ob = r.boxes[t].numpy()
            iou = _box_iou(gb, ob) if len(g) and len(ob) else np.zeros((len(g), len(ob)))
            per.append((g[:, 1].astype(int).tolist(), r.ids[t].tolist(), iou))
        ids = {i for f in r.ids for i in f.tolist()}
        print(
            json.dumps(
                {
                    "case": f"poses:MOT17-09:min_cutoff={cutoff}",
                    "frames": n,
                    "size": list(clip.shape[1:3]),
                    "tracks": len(ids),
                    "jitter": round(_jitter(r), 5),
                    **_id_switches(per),
                    **stats,
                    "ms_per_frame": round(stats["warm_s"] / n * 1e3),
                }
            )
        )


def anonymize() -> None:
    """#16: retinaface-resnet50 on every 20th WIDER FACE val image; the video mode on a DAVIS clip."""
    from scipy.io import loadmat  # noqa: PLC0415

    from fastforks import pose  # noqa: PLC0415

    faces = pose.load("retinaface-resnet50", score_threshold=0.1)
    mat = loadmat(WIDER / "gt" / "wider_face_val.mat")
    sets = {s: loadmat(WIDER / "gt" / f"wider_{s}_val.mat")["gt_list"] for s in ("easy", "medium")}
    covered = {"easy": [0, 0], "medium": [0, 0]}
    times, k = [], 0
    torch.cuda.reset_peak_memory_stats()
    for e, event in enumerate(mat["event_list"]):
        for i, f in enumerate(mat["file_list"][e][0]):
            k += 1
            if k % 20:
                continue
            img = np.asarray(
                Image.open(WIDER / "WIDER_val" / "images" / str(event[0][0]) / f"{f[0][0]}.jpg").convert("RGB")
            )
            torch.cuda.synchronize()
            t = time.perf_counter()
            r = pose.anonymize(img, faces=faces)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
            mask = r.mask[0].numpy()
            boxes = mat["face_bbx_list"][e][0][i][0].astype(int)
            for s, lists in sets.items():
                for j in np.asarray(lists[e][0][i][0], dtype=np.int64).reshape(-1) - 1:
                    x, y, w, h = boxes[j]
                    covered[s][1] += 1
                    covered[s][0] += bool(mask[y : y + max(h, 1), x : x + max(w, 1)].mean() >= COVERED)
    print(
        json.dumps(
            {
                "case": "anonymize:widerface-val-every20",
                "images": len(times),
                **{f"covered_{s}": f"{c}/{n} = {c / n:.3f}" for s, (c, n) in covered.items()},
                "first_s": round(times[0], 3),
                "median_ms": round(statistics.median(times[1:]) * 1e3),
                "peak_alloc_mb": round(torch.cuda.max_memory_allocated() / 2**20),
                "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20),
            }
        )
    )
    n = 60
    clip = _frames(DAVIS / "JPEGImages" / "480p" / "schoolgirls", n)
    rows = {}
    for video in (False, True):
        r, stats = _timed(lambda v=video: pose.anonymize(clip, faces=faces, video=v))
        rows[video] = r
        print(
            json.dumps(
                {
                    "case": f"anonymize:schoolgirls:video={video}",
                    "frames": n,
                    "face_boxes": sum(len(b) for b in r.faces),
                    "frames_with_fewer_faces_than_max": sum(len(b) < max(len(x) for x in r.faces) for b in r.faces),
                    **stats,
                    "ms_per_frame": round(stats["warm_s"] / n * 1e3),
                }
            )
        )
    extra = sum(len(b) - len(a) for a, b in zip(rows[False].faces, rows[True].faces, strict=True))
    print(json.dumps({"case": "anonymize:schoolgirls:held", "extra_boxes_video_mode": extra}))


if __name__ == "__main__":
    {"instances": instances, "poses": poses, "anonymize": anonymize}[sys.argv[1]]()
