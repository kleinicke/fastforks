"""What a user with default settings sees: `load(ref)` (mode auto, default device/dtype), size A then a new size B.

Per size: first call, second call, median of 7 steady calls, peak allocated / reserved over that size; then A again
(first call back on a seen size). Default torch threads / allocator unless the caller's env sets them.
usage: probe.py REF HxW HxW
"""

from __future__ import annotations

import importlib
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import speed_check as sc  # noqa: E402

from fastforks._core.bench import BenchSize, bench_inputs  # noqa: E402

ref, sizes = sys.argv[1], [tuple(int(v) for v in s.split("x")) for s in sys.argv[2:]]
spec = sc.jobs([ref], ["portable"])[0]
torch.manual_seed(0)


def sync() -> None:
    torch.cuda.synchronize()


t0 = time.perf_counter()
task = importlib.import_module(f"fastforks.{spec['task']}")
t1 = time.perf_counter()
m = task.load(ref)
sync()
row = {
    "ref": ref, "task": spec["task"], "import_s": round(t1 - t0, 2), "load_s": round(time.perf_counter() - t1, 2),
    "mode": m.backend.mode, "dtype": str(m.backend.dtype), "kernels": len(m.backend.kernels),
    "threads": torch.get_num_threads(), "sizes": [],
}
for h, w in [*sizes, sizes[0]]:
    args, kw = bench_inputs(m, BenchSize(h, w, sc.VIEWS.get(ref, 8)))
    sync()
    torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(9):
        sync()
        t = time.perf_counter()
        with torch.inference_mode():
            m(*args, **kw)
        sync()
        ts.append(1e3 * (time.perf_counter() - t))
    row["sizes"].append({
        "size": f"{h}x{w}", "first_ms": round(ts[0], 1), "second_ms": round(ts[1], 2),
        "ms": round(statistics.median(ts[2:]), 2),
        "peak_alloc_mb": round(torch.cuda.max_memory_allocated() / 2**20),
        "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20),
    })
    del args, kw
print(json.dumps(row), flush=True)
