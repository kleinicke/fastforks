"""auto_portable refs under default user settings: `load(ref, mode=M)` (default dtype, threads, allocator).

Per size: first call, median of 7 steady calls after 2 warm-ups, peak allocated / reserved. usage: modes.py MODE REF ...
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

MODE, REFS = sys.argv[1], sys.argv[2:]
for ref in REFS:
    torch.manual_seed(0)
    try:
        spec = sc.jobs([ref], ["portable"])[0]
        m = importlib.import_module(f"fastforks.{spec['task']}").load(ref, mode=MODE)
        row = {"ref": ref, "mode": m.backend.mode, "dtype": str(m.backend.dtype), "sizes": []}
        for h, w in ((480, 640), (1080, 1920)):
            args, kw = bench_inputs(m, BenchSize(h, w, sc.VIEWS.get(ref, 8)))
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            ts = []
            for _ in range(10):
                torch.cuda.synchronize()
                t = time.perf_counter()
                with torch.inference_mode():
                    m(*args, **kw)
                torch.cuda.synchronize()
                ts.append(1e3 * (time.perf_counter() - t))
            row["sizes"].append({
                "size": f"{h}x{w}", "first_ms": round(ts[0], 1), "ms": round(statistics.median(ts[3:]), 2),
                "peak_alloc_mb": round(torch.cuda.max_memory_allocated() / 2**20),
                "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20),
            })
            del args, kw
    except Exception as e:  # noqa: BLE001
        row = {"ref": ref, "mode": MODE, "error": f"{type(e).__name__}: {e}"[:300]}
    print(json.dumps(row), flush=True)
    del m
    torch.cuda.empty_cache()
