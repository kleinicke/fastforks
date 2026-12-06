"""halo_conv beyond HRNet (LOG 202 scan): every fx-optimized family, with `cnn.to_halo3` appended to `_fuse_cnn` when
HALO=1 (else unchanged: `before`). Kernels mode, bench input at H x W; protocol: first call, 3 warm-ups, peak reset,
median of 3 rounds x median of 5, peak over resident. All output tensors are saved; `after` reports torch.equal
against `before`. usage: scan.py REF H W
"""
import dataclasses
import json
import os
import statistics
import subprocess
import sys
import time
import warnings

import torch

import fastforks
from fastforks import _optimize
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks._optimize import cnn

warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
root = "/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean"
raw = "/home/florian/.cache/ff_r5_tmp/halo_scan"
os.makedirs(raw, exist_ok=True)
commit = subprocess.run(["git", "-C", root, "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True).stdout.strip()
label = "after" if os.environ.get("HALO") == "1" else "before"
replaced = []
_f = _optimize._fuse_cnn


def _fuse(gm, names, report):
    n = _f(gm, names, report)
    if label == "after":
        replaced.append(cnn.to_halo3(gm))
    return n


_optimize._fuse_cnn = _fuse
m = fastforks.load(ref, mode="kernels", device="cuda")
if label == "after" and os.environ.get("COUNT") == "1":  # the queue's first pass: count the rewritten convs only
    print(json.dumps({"ref": ref, "count": replaced}), flush=True)
    sys.exit()
args, kw = bench_inputs(m, BenchSize(h, w, 8))


def leaves(o):
    if isinstance(o, torch.Tensor):
        return [o]
    if dataclasses.is_dataclass(o):
        return [t for f in dataclasses.fields(o) for t in leaves(getattr(o, f.name))]
    if isinstance(o, (list, tuple)):
        return [t for x in o for t in leaves(x)]
    if isinstance(o, dict):
        return [t for x in o.values() for t in leaves(x)]
    return []


torch.cuda.synchronize()
resident = torch.cuda.memory_allocated()
with torch.inference_mode():
    t = time.perf_counter()
    m(*args, **kw)
    torch.cuda.synchronize()
    first = time.perf_counter() - t
    for _ in range(3):
        m(*args, **kw)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    meds = []
    for _ in range(3):
        ts = []
        for _ in range(5):
            torch.cuda.synchronize()
            t = time.perf_counter()
            m(*args, **kw)
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        meds.append(statistics.median(ts))
    peak = torch.cuda.max_memory_allocated() - resident
    outs = [t.cpu() for t in leaves(m(*args, **kw))]
tag = f"{ref}_{h}x{w}"
torch.save(outs, f"{raw}/{label}_{tag}.pt")
cmp = ""
if label == "after" and os.path.exists(f"{raw}/before_{tag}.pt"):
    b = torch.load(f"{raw}/before_{tag}.pt")
    eq = len(b) == len(outs) and all(x.shape == y.shape and torch.equal(x, y) for x, y in zip(outs, b))
    cmp = f"equal={eq} n={len(outs)}"
row = {"ref": ref, "label": label, "replaced": replaced, "input": f"{h}x{w}", "ms": round(statistics.median(meds) * 1e3, 3),
       "rounds": [round(x * 1e3, 3) for x in meds], "first_s": round(first, 3),
       "peak_over_resident_mib": round(peak / 2**20, 1), "resident_mib": round(resident / 2**20, 1), "vs_before": cmp,
       "commit": commit, "gpu": torch.cuda.get_device_name(), "date": time.strftime("%Y-%m-%d %H:%M"),
       "command": " ".join(sys.argv)}
print(json.dumps(row), flush=True)
with open(f"{root}/results/kgap_trt/halo_scan/scan.jsonl", "a") as f:
    f.write(json.dumps(row) + "\n")
