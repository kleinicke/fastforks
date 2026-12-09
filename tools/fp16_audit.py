"""fp16 overflow audit: a representative model per family at the floor size and 2x / 4x of it, fp16 vs fp32.

    python tools/fp16_audit.py list > refs.txt          # one ref per (task, family) with its floor input
    python tools/fp16_audit.py run --out audit.jsonl REF ...   # one JSON row per (ref, scale, config)

Configs: `portable32` (reference), `portable16`, `kernels16` (the validated dtype of each). A row has `finite` (every
float output tensor is finite), `rel` (max |out - ref| / (max |ref| + 1e-6) over the float outputs against portable32)
and `status`. Heavy: run under a capped unit and a GPU lock.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import importlib
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from collections.abc import Iterable

FLOOR = Path(__file__).resolve().parents[1] / "docs" / "data" / "speed.jsonl"
CONFIGS = (("portable32", "portable", torch.float32), ("portable16", "portable", None), ("kernels16", "kernels", None))


def _floor() -> dict[str, tuple[str, int, int, int]]:
    """Map ref -> (task, h, w, params-ish rank) of the kernels floor row on the 5060 Ti, smallest ms first."""
    best: dict[str, tuple[float, str, int, int]] = {}
    for line in FLOOR.read_text().splitlines():
        r = json.loads(line)
        if r.get("mode") != "kernels" or r.get("ms") is None or "5060 Ti" not in r.get("gpu", ""):
            continue
        h, w = (int(x) for x in r["input"].split("x")[-2:])
        if r["ref"] not in best or r["ms"] < best[r["ref"]][0]:
            best[r["ref"]] = (r["ms"], r["task"], h, w)
    return {k: (v[1], v[2], v[3], int(v[0] * 1000)) for k, v in best.items()}


def _children(x: object) -> Iterable[object]:
    if isinstance(x, dict):
        return x.values()
    if isinstance(x, (list, tuple)):
        return x
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return [getattr(x, f.name) for f in dataclasses.fields(x)]
    return vars(x).values() if hasattr(x, "__dict__") else ()


def _flat(x: object, out: list[torch.Tensor]) -> None:
    if isinstance(x, torch.Tensor):
        if x.is_floating_point():
            out.append(x.detach().float().cpu())
    elif isinstance(x, np.ndarray):
        if x.dtype.kind == "f":
            out.append(torch.from_numpy(x.astype(np.float32)))
    else:
        for v in _children(x):
            _flat(v, out)


def _list() -> None:
    from fastforks._core import registry  # noqa: PLC0415

    fl = _floor()
    fam: dict[tuple[str, str], tuple[int, str]] = {}
    for ref, (task, _h, _w, cost) in fl.items():
        try:
            card, _v = registry.resolve_any(ref)
        except Exception:  # noqa: BLE001, S112
            continue
        k = (task, card.family)
        if k not in fam or cost < fam[k][0]:
            fam[k] = (cost, ref)
    for (task, family), (_c, ref) in sorted(fam.items()):
        _t, h, w, _ = fl[ref]
        print(task, family, ref, h, w)


def _row(
    ref: str, task: str, config: tuple[str, str, torch.dtype | None], hw: tuple[int, int], ref_out: list | None
) -> dict:
    from fastforks._core.bench import BenchSize, bench_inputs  # noqa: PLC0415

    (cfg, mode, dtype), (h, w) = config, hw
    rec: dict = {"ref": ref, "task": task, "config": cfg, "hw": [h, w]}
    model = None
    try:
        model = importlib.import_module(f"fastforks.{task}").load(ref, mode=mode, device="cuda", dtype=dtype)
        torch.manual_seed(0)
        inputs, kwargs = bench_inputs(model, BenchSize(h, w))
        res = model(*inputs, **kwargs)
        torch.cuda.synchronize()
        outs: list[torch.Tensor] = []
        _flat(res, outs)
        rec["finite"] = all(bool(torch.isfinite(o).all()) for o in outs)
        rec["n_out"] = len(outs)
        rec["nonfinite"] = int(sum((~torch.isfinite(o)).sum() for o in outs))
        rec["status"] = "ok"
        rec["_outs"] = outs
        if ref_out is not None and len(ref_out) == len(outs):
            rel = 0.0
            for a, b in zip(outs, ref_out, strict=True):
                if a.shape != b.shape or not b.numel():
                    continue
                ok = torch.isfinite(a) & torch.isfinite(b)
                if ok.any():
                    rel = max(rel, float((a[ok] - b[ok]).abs().max() / (b[ok].abs().max() + 1e-6)))
            rec["rel"] = round(rel, 5)
    except torch.OutOfMemoryError:
        rec["status"] = "oom"
    except Exception as e:  # noqa: BLE001
        rec["status"] = "error"
        rec["why"] = f"{type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}"
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return rec


def _run(args: argparse.Namespace) -> int:
    from fastforks._core import registry  # noqa: PLC0415

    fl = _floor()
    for ref in args.refs:
        task, h0, w0, _ = fl[ref]
        for s in args.scales:
            h, w = int(h0 * s), int(w0 * s)
            if h * w > args.max_px:
                continue
            ref_out = None
            for config in CONFIGS:
                cfg = config[0]
                rec = _row(ref, task, config, (h, w), ref_out)
                outs = rec.pop("_outs", None)
                if cfg == "portable32":
                    ref_out = outs
                with Path(args.out).open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(json.dumps(rec), flush=True)
                if rec["status"] == "oom" and cfg == "portable32":
                    break
            if ref_out is None:
                break
    del registry
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--scales", type=float, nargs="+", default=[1, 2, 4])
    r.add_argument("--max-px", type=int, default=12_000_000)
    r.add_argument("refs", nargs="+")
    args = ap.parse_args()
    if args.cmd == "list":
        _list()
        return 0
    return _run(args)


if __name__ == "__main__":
    sys.exit(main())
