"""Score a fixed TensorRT tracking benchmark against portable FP16 on TAP-Vid DAVIS.

    python tools/speed_check.py run --only cotracker3-online --modes tensorrt --save-engines plans --out speed.jsonl
    python tools/eval_tracking_trt.py --ref cotracker3-online --engine plans/DIGEST.engine --out clips.jsonl

Use the engine_sha256 from the timing row. Load only an engine you trust.
The first 24 frames are resized to 480 x 854. Query all annotated points visible on
frames 0, 4, 8, 12, 16, 20 and 22. Fill the rest of the 256 slots with frame-zero
grid points. Those take part in attention but are excluded from the scores. Compare
only frames after each prompt and macro-average over clips, separately from the
full-sequence query-first benchmark.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from eval_tracking import ROOT, metrics, sequences
from fastforks import TensorRTEngine, tracking
from fastforks._core.files import sha256_of
from fastforks.tracking._api import BENCH_FRAMES, BENCH_GRID, grid_queries

HEIGHT, WIDTH = 480, 854
PROMPTS = np.array([0, 4, 8, 12, 16, 20, 22])
SCALE = np.array([WIDTH, HEIGHT], dtype=np.float32)
RASTER = 256
VISIBLE = 0.5
SECOND_WINDOW_START = 16
COUNT = BENCH_GRID**2
DATASET = "tapvid-davis-fixed-24x256-480x854"


def prompts(points: np.ndarray, occluded: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return prompt tensors and annotations in matching order, including repeated points."""
    track, index = np.nonzero(~occluded[:, PROMPTS])
    if not 0 < len(track) <= COUNT:
        msg = f"expected 1 to {COUNT} visible prompts, got {len(track)}"
        raise ValueError(msg)
    first = PROMPTS[index]
    xy = points[track, first] * SCALE - 0.5
    queries = np.column_stack([first, xy]).astype(np.float32)
    return queries, first, occluded[track], points[track] * RASTER


def _predictions(out: dict[str, torch.Tensor], count: int) -> tuple[np.ndarray, np.ndarray]:
    if out["tracks"].shape != (BENCH_FRAMES, COUNT, 2) or out["visibility"].shape != (BENCH_FRAMES, COUNT):
        msg = "tracking outputs must contain a position and visibility for each frame and query"
        raise ValueError(msg)
    points = out["tracks"].float().cpu().numpy()
    visibility = out["visibility"].float().cpu().numpy()
    if not np.isfinite(points).all() or not np.isfinite(visibility).all():
        msg = "non-finite tracking predictions"
        raise ValueError(msg)
    return points.transpose(1, 0, 2)[:count], visibility.T[:count] <= VISIBLE


def compare(
    first: np.ndarray,
    occ: np.ndarray,
    gt: np.ndarray,
    portable: dict[str, torch.Tensor],
    engine: dict[str, torch.Tensor],
) -> dict[str, Any]:
    """Score only the labeled prompts. Compare displacement in input pixels and metrics in the DAVIS raster."""
    x, a = _predictions(portable, len(first))
    y, b = _predictions(engine, len(first))
    after = np.arange(BENCH_FRAMES)[None] > first[:, None]
    visible = after & ~a & ~b
    # Report annotated points missed by both models too. Their coordinates need
    # not agree, even when the predicted visibility masks are identical.
    labeled = after & ~occ
    missed = labeled & a & b
    distance = np.linalg.norm(x - y, axis=-1)
    return {
        "n": len(first),
        "late": int((first >= SECOND_WINDOW_START).sum()),
        "after": int(after.sum()),
        "visible": int(visible.sum()),
        "flips": int(((a != b) & after).sum()),
        "max": float(distance[after].max()),
        "visible_max": float(distance[visible].max(initial=0)),
        "sum": float(distance[after].sum()),
        "visible_sum": float(distance[visible].sum()),
        "labeled_visible": int(labeled.sum()),
        "labeled_visible_max": float(distance[labeled].max(initial=0)),
        "labeled_visible_sum": float(distance[labeled].sum()),
        "missed_by_both": int(missed.sum()),
        "missed_by_both_max": float(distance[missed].max(initial=0)),
        "portable": metrics(first, occ, gt, a, (x + 0.5) * (RASTER / SCALE)),
        "tensorrt": metrics(first, occ, gt, b, (y + 0.5) * (RASTER / SCALE)),
    }


@torch.inference_mode()
def evaluate(ref: str, path: Path, out: Path) -> None:
    """Evaluate the same fixed inputs on a trusted engine and its portable module."""
    digest = sha256_of(path)
    engine = TensorRTEngine(path)
    expected = ((BENCH_FRAMES, 3, HEIGHT, WIDTH), (COUNT, 3))
    if tuple(engine.shapes[k] for k in engine.inputs) != expected:
        msg = f"expected a tracking engine with shapes {expected}"
        raise ValueError(msg)
    module = tracking.load(ref, mode="portable", device="cuda").module()
    evaluate_pair(ref, digest, out, module, engine.run)


_Predict = Callable[[torch.Tensor, torch.Tensor], dict[str, torch.Tensor]]


@torch.inference_mode()
def evaluate_pair(ref: str, digest: str, out: Path, portable: _Predict, candidate: _Predict) -> None:
    """Compare a full engine or a staged tracker on exactly the same video and prompt set."""
    names = sequences(1)
    if not names:
        msg = f"no TAP-Vid DAVIS sequences in {ROOT}"
        raise FileNotFoundError(msg)
    rows: list[dict[str, Any]] = []
    with out.open("x", encoding="utf-8") as file:
        for name in names:
            with np.load(ROOT / f"{name}.npz", allow_pickle=False) as data:
                frames = data["video"][:BENCH_FRAMES]
                q, first, occ, gt = prompts(data["points"][:, :BENCH_FRAMES], data["occluded"][:, :BENCH_FRAMES])
            if len(frames) != BENCH_FRAMES:
                msg = f"{name} needs at least {BENCH_FRAMES} frames"
                raise ValueError(msg)
            images = [np.asarray(Image.fromarray(f).resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)) for f in frames]
            video = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous().cuda().float() / 255
            queries = grid_queries(HEIGHT, WIDTH, BENCH_GRID, video.device)
            queries[: len(q)] = torch.from_numpy(q).cuda()
            result = compare(first, occ, gt, portable(video, queries), candidate(video, queries))
            row = {"ref": ref, "dataset": DATASET, "engine": digest, "name": name, **result}
            print(json.dumps(row, allow_nan=False), file=file, flush=True)
            rows.append(row)
    for mode in ("portable", "tensorrt"):
        print(ref, mode, {k: 100 * statistics.mean(r[mode][k] for r in rows) for k in ("aj", "delta_avg", "oa")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.ref, args.engine, args.out)
