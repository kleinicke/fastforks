"""TAPIR / BootsTAPIR channels-last A/B, kernels mode, one ref per process: base vs channels-last variants.

    python ab.py REF H W [--out rows.jsonl]

cl_all: the whole network channels-last; cl_backbone: ResNet + extra convs; cl_cost: the cost-volume convs (hid1-3); cl_hNM: hidN, hidM only.
Protocol: first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5; eager and graph (as shipped).
Parity vs base: torch.equal / max |diff| of tracks and visibility on the bench input.
"""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

from fastforks._core import linux_graph_defaults as lgd
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.tracking import load

ROUNDS, CALLS = 3, 5
_allows = lgd.allows
CL = torch.channels_last


def _apply(net, variant: str) -> None:  # noqa: ANN001
    if variant == "cl_all":
        net.to(memory_format=CL)
    elif variant == "cl_backbone":
        net.resnet_torch.to(memory_format=CL)
        if net.extra_convs is not None:
            net.extra_convs.to(memory_format=CL)
    elif variant == "cl_cost":
        for k in ("hid1", "hid2", "hid3"):
            net.torch_cost_volume_track_mods[k].to(memory_format=CL)
    elif variant.startswith("cl_h"):  # cl_h13: hid1 + hid3 ...
        for d in variant[4:]:
            net.torch_cost_volume_track_mods[f"hid{d}"].to(memory_format=CL)
    elif variant == "cl_res_cost":
        net.resnet_torch.to(memory_format=CL)
        for k in ("hid1", "hid2", "hid3"):
            net.torch_cost_volume_track_mods[k].to(memory_format=CL)


def _admitted(model, args):  # noqa: ANN001, ANN202
    try:
        return bool(_allows(model, args[0]))
    except Exception as e:  # noqa: BLE001
        return repr(e)[:80]


def _call(model, args, kw):  # noqa: ANN001, ANN202
    r = model(*args, **kw)
    return {k: torch.as_tensor(getattr(r, k) if not isinstance(r, dict) else r[k]).float().cpu()
            for k in ("tracks", "visibility")}


def _time(model, args, kw):  # noqa: ANN001, ANN202
    for _ in range(3):
        model(*args, **kw)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    rounds = []
    for _ in range(ROUNDS):
        ts = []
        for _ in range(CALLS):
            torch.cuda.synchronize()
            t = time.perf_counter()
            model(*args, **kw)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t) * 1e3)
        rounds.append(statistics.median(ts))
    mb = 1 << 20
    return round(statistics.median(rounds), 3), torch.cuda.max_memory_allocated() // mb, torch.cuda.max_memory_reserved() // mb


def main() -> None:
    ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    out = sys.argv[5] if len(sys.argv) > 5 and sys.argv[4] == "--out" else None
    variants = sys.argv[6].split(",") if len(sys.argv) > 6 else ["base", "cl_all", "cl_backbone", "cl_cost", "cl_res_cost", "base"]
    torch.manual_seed(0)
    args = kw = None
    rows, ref_outs = [], {}
    for vi, variant in enumerate(variants):
        model = load(ref, mode="kernels", device="cuda")
        _apply(model._runner.net, variant)  # noqa: SLF001
        if args is None:
            args, kw = bench_inputs(model, BenchSize(h, w))
        row = {"variant": variant, "run": vi}
        for side in ("eager", "graph"):
            lgd.allows = (lambda m, c=None: False) if side == "eager" else _allows
            torch.cuda.synchronize()
            t = time.perf_counter()
            model(*args, **kw)
            torch.cuda.synchronize()
            first = round((time.perf_counter() - t) * 1e3, 1)
            ms, alloc, res = _time(model, args, kw)
            o = _call(model, args, kw)
            if variant == "base" and side not in ref_outs:
                ref_outs[side] = o
            b = ref_outs[side]
            row[side] = {"ms": ms, "first_ms": first, "peak_alloc_mb": alloc, "peak_reserved_mb": res,
                         "admitted": _admitted(model, args),
                         "same_as_base": all(torch.equal(o[k], b[k]) for k in o),
                         "maxdiff": {k: float((o[k] - b[k]).abs().amax()) for k in o},
                         "meandiff": {k: float((o[k] - b[k]).abs().mean()) for k in o}}
        lgd.allows = _allows
        print(json.dumps(row), flush=True)
        rows.append(row)
        if hasattr(model, "release_graphs"):
            model.release_graphs()
        del model
        torch.cuda.empty_cache()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    meta = {"ref": ref, "size": f"{h}x{w}", "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "commit": commit, "date": time.strftime("%Y-%m-%d"),
            "protocol": "first call, 3 warm-up, peak reset, median of 3 rounds x median of 5"}
    if out:
        with Path(out).open("a") as f:
            f.write(json.dumps(meta | {"rows": rows}) + "\n")


if __name__ == "__main__":
    main()
