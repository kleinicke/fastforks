"""Kernels vs portable outputs of one model on this device, on the speed survey's synthetic inputs (any weights).

    python tools/mode_parity_device.py REF 224x224 [--dtype float16] [--out rows.jsonl]

A check that needs no golden. Three loads on the same `bench_inputs`: portable float32 (the reference), portable at
the survey's dtype (the control) and kernels at that dtype (as the survey loads it). The kernels error against the
reference is judged against the control's: random stand-in weights (`randrun.sh` on a board without the checkpoint)
amplify ordinary float16 rounding far beyond what trained weights do, so a fixed bound cannot tell a broken kernel
from precision noise, while a kernel that misbehaves on this GPU only is far worse than the plain float16 path.
It does not judge accuracy; the goldens on other hardware do. Float leaves report the 99th-percentile difference
relative to the reference's largest magnitude and the cosine similarity, integer and bool leaves the fraction of
equal elements. Leaves whose shapes differ (detections after a score threshold, for instance) decide nothing.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import gc
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs

sys.path.insert(0, str(Path(__file__).parent))
from speed_check import SWAPPED, VIEWS

# Kernels may be this many times further from the float32 reference than portable at the same dtype, or within the
# floors, before a leaf counts as a mismatch. The cosine floor allows decoded outputs (keypoints, labels) whose
# near-tied maxima flip on random weights; a broken kernel lands far below it.
FACTOR, REL_P99_FLOOR, COS_FLOOR = 3.0, 0.02, 0.99
INT_EQUAL_OK = 0.99  # labels / indices: near-ties may flip a few


def _leaves(out: Any, prefix: str = "") -> dict[str, np.ndarray]:  # noqa: ANN401 - any task's result
    """The tensors / arrays of a result, by path."""
    if isinstance(out, torch.Tensor):
        t = out.detach().cpu()
        return {prefix: (t.float() if t.dtype == torch.bfloat16 else t).numpy()}
    if isinstance(out, np.ndarray):
        return {prefix: out}
    if isinstance(out, (int, float, bool)) and not isinstance(out, str):
        return {prefix: np.asarray(out)}
    if isinstance(out, dict):
        items = out.items()
    elif isinstance(out, (list, tuple)):
        items = enumerate(out)
    elif dataclasses.is_dataclass(out):
        items = ((f.name, getattr(out, f.name)) for f in dataclasses.fields(out))
    elif hasattr(out, "__dict__"):
        items = vars(out).items()
    else:
        return {}
    leaves: dict[str, np.ndarray] = {}
    for k, v in items:
        leaves |= _leaves(v, f"{prefix}.{k}")
    return leaves


def _outputs(ref: str, mode: str, h: int, w: int, dtype: str) -> dict[str, np.ndarray]:
    model = fastforks.load(ref, mode=mode, device="cuda", dtype=dtype)
    torch.manual_seed(0)
    args, kw = bench_inputs(model, BenchSize(h, w, VIEWS.get(ref, 8)))
    model(*args, **kw)  # first call: compiles / tunes / captures as a user's does
    torch.manual_seed(0)
    leaves = _leaves(model(*args, **kw))
    torch.cuda.synchronize()
    del model, args, kw
    gc.collect()
    torch.cuda.empty_cache()
    return {k: np.array(v, copy=True) for k, v in leaves.items()}


def _error(ref: np.ndarray, got: np.ndarray) -> dict[str, Any]:
    """`got` against the float32 `ref`: shapes, non-finite counts, relative p99 difference, cosine / equal fraction."""
    if ref.shape != got.shape:
        return {"kind": "shape", "shape": list(got.shape)}
    if ref.dtype.kind in "iub" and got.dtype.kind in "iub":
        return {"kind": "int", "equal": round(float(np.mean(ref == got)) if ref.size else 1.0, 6)}
    x, y = ref.astype(np.float64).ravel(), got.astype(np.float64).ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    row: dict[str, Any] = {"kind": "float", "nonfinite": int((~np.isfinite(y)).sum())}
    if not ok.any():
        return row
    x, y = x[ok], y[ok]
    scale = float(np.max(np.abs(x))) or 1.0
    nx, ny = float(np.linalg.norm(x)), float(np.linalg.norm(y))
    cos = float(x @ y / (nx * ny)) if nx and ny else float(nx == ny)
    return row | {"rel_p99": round(float(np.percentile(np.abs(x - y), 99)) / scale, 6), "cos": round(cos, 6)}


def _leaf_verdict(ctl: dict[str, Any], ker: dict[str, Any]) -> str | None:
    """`mismatch`, `ok`, or None when the leaf decides nothing (shapes differ, nothing finite to compare)."""
    if "shape" in (ctl["kind"], ker["kind"]):
        return None
    if ker["kind"] == "int":
        return "ok" if ker["equal"] >= min(INT_EQUAL_OK, ctl.get("equal", 1.0)) else "mismatch"
    if ker["nonfinite"] > ctl["nonfinite"]:
        return "mismatch"
    if "cos" not in ker:
        return None
    if "cos" not in ctl:  # the control overflowed where kernels did not: no yardstick, kernels within the floors
        return "ok" if ker["rel_p99"] <= REL_P99_FLOOR and ker["cos"] >= COS_FLOOR else None
    p99_ok = ker["rel_p99"] <= max(REL_P99_FLOOR, FACTOR * ctl["rel_p99"])
    cos_ok = 1 - ker["cos"] <= max(1 - COS_FLOOR, FACTOR * (1 - ctl["cos"]))
    return "ok" if p99_ok and cos_ok else "mismatch"


def verdict(leaves: dict[str, dict[str, Any]]) -> str:
    """`mismatch` if any leaf is one, `ok` if every array leaf decided `ok`, else `inconclusive` (scalars: flags)."""
    seen = [_leaf_verdict(v["control"], v["kernels"]) for v in leaves.values() if v["size"] > 1]
    if "mismatch" in seen:
        return "mismatch"
    return "ok" if seen and all(v == "ok" for v in seen) else "inconclusive"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("input", help="HxW as a survey row has it")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--out")
    a = ap.parse_args()
    h, w = (int(v) for v in a.input.split("x")[-2:])
    if a.ref in SWAPPED:
        h, w = w, h
    ref = _outputs(a.ref, "portable", h, w, "float32")
    ctl = _outputs(a.ref, "portable", h, w, a.dtype)
    ker = _outputs(a.ref, "kernels", h, w, a.dtype)
    keys = ref.keys() & ctl.keys() & ker.keys()
    leaves = {
        k: {"size": int(ref[k].size), "control": _error(ref[k], ctl[k]), "kernels": _error(ref[k], ker[k])}
        for k in sorted(keys)
    }
    missing = sorted((ref.keys() | ker.keys()) - keys)
    row = {
        "ref": a.ref,
        "input": a.input,
        "dtype": a.dtype,
        "gpu": torch.cuda.get_device_name(),
        "date": dt.datetime.now(dt.timezone.utc).date().isoformat(),
        "verdict": "mismatch" if ref.keys() ^ ker.keys() else verdict(leaves),
        "missing": missing,
        "leaves": leaves,
    }
    line = json.dumps(row)
    print(line)
    if a.out:
        with Path(a.out).open("a") as f:
            f.write(line + "\n")


if __name__ == "__main__":
    main()
