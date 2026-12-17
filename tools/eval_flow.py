"""Real-world optical-flow accuracy of fastforks models on KITTI 2015 train (200 pairs, flow_occ ground truth).

    python tools/eval_flow.py --refs raft-large,raft-small --modes portable,kernels --commit HEAD --out native.jsonl
    python tools/eval_flow.py --refs raft-large --modes portable --resize 1080x1920 --commit HEAD --out hd.jsonl
    python tools/eval_flow.py --refs raft-large --modes tensorrt --engine raft.engine \
        --resize 1080x1920 --commit HEAD --out hd.jsonl

Use --resize HxW to check a benchmark resolution or --pad-to HxW to replicate the bottom and right edges.
Both modes map the predictions back to the original KITTI pixel grid before scoring. Their dataset names differ
from native evaluation. For TensorRT pass a trusted, fixed-shape engine of the named model built for this device.
The evaluator records the engine digest and includes estimated resident TensorRT allocations in the peak.

The default workload uses the full pair from KITTI (frames _10 -> _11 of image_2, no cropping or resizing).
The ground truth is the 16-bit flow_occ PNG: u, v = (value - 2^15) / 64, valid where
the third channel is > 0. EPE = mean over pairs of the per-pair mean end-point error over the valid pixels; Fl-all = the
share of all valid pixels of all pairs (pooled) whose error is > 3 px and > 5 % of the GT magnitude, as in the RAFT and
SEA-RAFT evaluation code. Timings include upload and input transforms after one untimed warm-up call. They exclude
downloading the final prediction. Peaks include the model. The JSONL output has one row per (ref, mode),
in the format of the other docs/data/*_eval.jsonl files. The modes `upstream` / `upstream16` run the original code
(`tools/_original.py`: fp32 / its fp16 tier) on the same pairs.
`portable32` runs the portable model in float32 and records a distinct precision tier.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from contextlib import closing
from dataclasses import dataclass
from functools import partial
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, TypeAlias

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from _data import DATA
from _prefetch import prefetch

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from fastforks import TensorRTEngine

DATASET = "kitti2015-train"
OUTLIER_PX, OUTLIER_REL = 3, 0.05  # KITTI Fl: error > 3 px and > 5 % of the ground-truth magnitude
FlowPair: TypeAlias = tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def read_kitti_flow(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """KITTI 16-bit flow PNG -> (flow [H, W, 2] float32 in px, valid [H, W] bool)."""
    bgr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)  # PIL cannot decode 16-bit 3-channel PNGs
    if bgr is None or bgr.dtype != np.uint16 or bgr.shape[-1:] != (3,):
        msg = f"{path}: not a 16-bit 3-channel KITTI flow PNG"
        raise ValueError(msg)
    raw = bgr[..., ::-1]  # cv2 order is B, G, R -> R = u, G = v, B = valid
    flow = (raw[..., :2].astype(np.float32) - 2**15) / 64
    return flow, raw[..., 2] > 0


def _pair_ids(root: Path, stop: int | None, start: int) -> list[str]:
    ids = sorted(p.name[:6] for p in (root / "flow_occ").glob("*_10.png"))[start:stop]
    if not ids:
        msg = f"no KITTI 2015 flow_occ files under {root}"
        raise FileNotFoundError(msg)
    return ids


def _read_pair(root: Path, pair_id: str) -> FlowPair:
    with (
        Image.open(root / "image_2" / f"{pair_id}_10.png") as a,
        Image.open(root / "image_2" / f"{pair_id}_11.png") as b,
    ):
        first, second = np.asarray(a.convert("RGB")), np.asarray(b.convert("RGB"))
    return pair_id, first, second, *read_kitti_flow(root / "flow_occ" / f"{pair_id}_10.png")


def load_pairs(root: Path, stop: int | None, start: int = 0) -> list[FlowPair]:
    """Load a bounded slice for callers that need the decoded pairs together."""
    return [_read_pair(root, pair_id) for pair_id in _pair_ids(root, stop, start)]


ORIGINAL = {"upstream": ("upstream", "original fp32"), "upstream16": ("upstream-fp16", "original fp16")}


def _original(ref: str, tier: str):  # noqa: ANN202 - (call(a, b) -> flow [2, H, W], dtype, how, note)
    import _original as og  # noqa: PLC0415 - needs the reference checkout (FF_*_REPO)

    o = og.load("flow", ref, tier)

    def call(a: np.ndarray, b: np.ndarray) -> torch.Tensor:
        return o(*o.prep(tuple(torch.from_numpy(x).cuda().permute(2, 0, 1) for x in (a, b))))[0]

    return call, o.dtype, o.how, o.note


def _size(text: str) -> tuple[int, int]:
    h, sep, w = text.partition("x")
    if not sep or not h.isdecimal() or not w.isdecimal() or min(int(h), int(w)) < 1:
        msg = "expected positive HxW, e.g. 1080x1920"
        raise argparse.ArgumentTypeError(msg)
    return int(h), int(w)


def _fixed_flow(
    predict: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    frames: torch.Tensor,
    size: tuple[int, int],
    *,
    pad: bool,
) -> torch.Tensor:
    """Apply the same input transform and inverse flow transform to portable and engine predictions."""
    h, w = frames.shape[-2:]
    height, width = size
    if pad:
        if h > height or w > width:
            msg = f"cannot pad {h}x{w} to {height}x{width}"
            raise ValueError(msg)
        frames = F.pad(frames, (0, width - w, 0, height - h), mode="replicate")
    else:
        frames = F.interpolate(frames, size, mode="bilinear", align_corners=False)
    flow = predict(frames[:1], frames[1:])
    if flow.shape != (1, 2, height, width):
        msg = f"expected flow [1, 2, {height}, {width}], got {tuple(flow.shape)}"
        raise ValueError(msg)
    if not torch.isfinite(flow).all():
        msg = "nonfinite flow before cropping or resampling"
        raise ValueError(msg)
    if pad:
        return flow[0, :, :h, :w]
    restored = F.interpolate(flow.float(), (h, w), mode="bilinear", align_corners=False)[0]
    restored[0].mul_(w / width)
    restored[1].mul_(h / height)
    return restored


@dataclass(frozen=True)
class FixedInput:
    """A fixed-size flow comparison, optionally using an existing TensorRT engine."""

    size: tuple[int, int]
    pad: bool = False
    engine: Path | None = None

    def metadata(self) -> dict:
        """Keep padded, resized and native evaluations in separate result tables."""
        label = f"{self.size[0]}x{self.size[1]}"
        return {"dataset": f"{DATASET}-flow-{'fixed' if self.pad else 'resized'}-{label}", "input": label}

    def engine_call(self) -> tuple[TensorRTEngine, str, int]:
        """Load a trusted engine and check its input contract before scoring."""
        from fastforks import TensorRTEngine  # noqa: PLC0415
        from fastforks._core.files import sha256_of  # noqa: PLC0415
        from speed_check import _device_available  # noqa: PLC0415

        if self.engine is None:
            msg = "TensorRT requires --engine"
            raise ValueError(msg)
        digest = sha256_of(self.engine)
        before = _device_available()
        net = TensorRTEngine(self.engine)
        expected = (1, 3, *self.size)
        if tuple(net.shapes[k] for k in net.inputs) != (expected, expected):
            msg = f"expected an engine accepting two RGB images of shape {expected}"
            raise ValueError(msg)
        return net, digest, before

    def wrap(
        self, predict: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    ) -> Callable[[np.ndarray, np.ndarray], torch.Tensor]:
        """Upload a KITTI pair, predict at the chosen size, then restore the flow field."""

        @torch.inference_mode()
        def call(a: np.ndarray, b: np.ndarray) -> torch.Tensor:
            frames = torch.from_numpy(np.stack((a, b))).cuda().permute(0, 3, 1, 2).contiguous().float() / 255
            return _fixed_flow(predict, frames, self.size, pad=self.pad)

        return call


def _predictor(ref: str, mode: str, fixed: FixedInput | None):  # noqa: ANN202
    import fastforks.flow as ff  # noqa: PLC0415 - after argparse, so --help is fast

    before = None
    extra: dict
    if mode == "tensorrt":
        if fixed is None:
            msg = "TensorRT requires a fixed input"
            raise ValueError(msg)
        net, digest, before = fixed.engine_call()
        call = fixed.wrap(net)
        dtype, how = None, None  # internal precision cannot be inferred from RGB input dtype
        extra = {"engine_sha256": digest, "backend": {"mode": mode, "engine_sha256": digest}}
    elif mode in ORIGINAL:
        if fixed:
            msg = "upstream comparisons require native inputs"
            raise ValueError(msg)
        call, dtype, how, note = _original(ref, mode)
        extra = {"note": note}
    else:
        backend_mode = "portable" if mode == "portable32" else mode
        model = ff.load(ref, mode=backend_mode, **({"dtype": "float32"} if mode == "portable32" else {}))
        dtype, how, call = str(model.backend.dtype), None, lambda a, b, m=model: m(a, b).flow
        extra = {"backend": {"mode": backend_mode, "dtype": dtype, "kernels": list(model.backend.kernels)}}
        if fixed:
            call = fixed.wrap(call)
    if fixed:
        extra.update(fixed.metadata())
    return call, dtype, how, extra, before


def evaluate(ref: str, mode: str, pairs: Iterable[FlowPair], base: dict, fixed: FixedInput | None = None) -> dict:
    remaining = iter(pairs)
    first = next(remaining)
    call, dtype, how, extra, before = _predictor(ref, mode, fixed)
    call(first[1], first[2])  # warm-up (untimed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    epes, ms, n_out, n_val = [], [], 0, 0
    pair_stats = []
    for pair_id, a, b, gt, valid in chain((first,), remaining):
        torch.cuda.synchronize()
        t = time.perf_counter()
        res = call(a, b)
        torch.cuda.synchronize()
        ms.append((time.perf_counter() - t) * 1000)
        f = res.float().cpu().numpy().transpose(1, 2, 0)
        if not np.isfinite(f).all():
            msg = f"{ref} {mode} returned nonfinite flow for {pair_id}"
            raise ValueError(msg)
        err = np.linalg.norm(f[valid] - gt[valid], axis=-1)
        mag = np.linalg.norm(gt[valid], axis=-1)
        epe = float(err.mean())
        outliers = int(((err > OUTLIER_PX) & (err > OUTLIER_REL * mag)).sum())
        valid_count = int(valid.sum())
        epes.append(epe)
        n_out += outliers
        n_val += valid_count
        pair_stats.append({"id": pair_id, "epe": epe, "outliers": outliers, "valid": valid_count, "ms": ms[-1]})
    metrics = {"epe": round(float(np.mean(epes)), 4), "fl_all": round(100 * n_out / n_val, 3)}
    docs_mode, column = ORIGINAL.get(mode, ("portable", "portable32") if mode == "portable32" else (mode, mode))
    row = {"ref": ref, "task": "flow", "tier": mode, "mode": docs_mode, "dtype": dtype, "how": how, "dataset": DATASET}
    row |= {"n": len(pair_stats), **metrics, "metrics": metrics, "ms_per_img": round(statistics.median(ms), 2)}
    row |= {"peak_alloc_mb": torch.cuda.max_memory_allocated() >> 20}
    row |= {"peak_reserved_mb": torch.cuda.max_memory_reserved() >> 20}
    if before is not None:
        from speed_check import _device_available  # noqa: PLC0415

        device_mb = max(0, round((before - _device_available()) / 2**20))
        row["device_mb"] = device_mb
        row["peak_alloc_mb"] += device_mb
        row["peak_reserved_mb"] += device_mb
    del call
    torch.cuda.empty_cache()
    return {**row, **extra, **base, "column": column, "pair_stats": pair_stats}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--refs", required=True, help="comma-separated model ids")
    ap.add_argument(
        "--modes",
        default="portable,kernels",
        help="comma-separated: portable32, portable, kernels, upstream, upstream16 (original code), tensorrt",
    )
    shape = ap.add_mutually_exclusive_group()
    shape.add_argument("--resize", type=_size, help="resize the pair to HxW and scale the result back")
    shape.add_argument("--pad-to", type=_size, help="replicate right and bottom edges to HxW and crop the result")
    ap.add_argument("--engine", type=Path, help="trusted fixed-shape TensorRT flow export for one ref")
    ap.add_argument("--root", type=Path, default=DATA / "stereo/KITTI/training", help="KITTI 2015 training dir")
    ap.add_argument("--stop", type=int, default=None, help="first N pairs only (smoke runs)")
    ap.add_argument("--start", type=int, default=0, help="first pair index (inclusive), for bounded measurement chunks")
    ap.add_argument("--commit", required=True, help="git commit of the measured src (the run dir may lack .git)")
    ap.add_argument("--source-id", help="immutable identifier of the measured source, including any local changes")
    ap.add_argument("--out", required=True, help="jsonl to append to")
    a = ap.parse_args()
    if a.start < 0 or (a.stop is not None and a.stop <= a.start):
        ap.error("--start must be nonnegative and less than --stop")
    size = a.resize or a.pad_to
    modes = a.modes.split(",")
    if (a.engine is not None) != ("tensorrt" in modes):
        ap.error("only --modes tensorrt accepts and requires --engine")
    if a.engine and (not size or "," in a.refs or modes != ["tensorrt"]):
        ap.error("use --engine with one ref, --modes tensorrt and --resize or --pad-to")
    if size and any(mode in ORIGINAL for mode in modes):
        ap.error("upstream comparisons require native inputs")
    fixed = FixedInput(size, a.pad_to is not None, a.engine) if size else None
    ids = _pair_ids(a.root, a.stop, a.start)
    base = {"commit": a.commit, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__}
    if a.source_id:
        base["source_id"] = a.source_id
    base |= {"date": time.strftime("%Y-%m-%d %H:%M"), "command": " ".join(["python", *sys.argv])}
    for ref in a.refs.split(","):
        for mode in modes:
            with closing(prefetch(partial(_read_pair, a.root), ids, workers=2)) as pairs:
                row = evaluate(ref, mode, pairs, base, fixed)
            with Path(a.out).open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(ref, mode, row["metrics"], row["ms_per_img"], row["peak_alloc_mb"], flush=True)


if __name__ == "__main__":
    main()
