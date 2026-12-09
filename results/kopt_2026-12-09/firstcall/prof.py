"""Where the first call (and a first call at a new size) spends its time, default user settings: `load(ref)`.

cProfile of call 1 at each size (self time per function, torch ops are their C builtins), plus wall ms of calls 1-3.
usage: prof.py REF HxW [HxW ...]
"""

from __future__ import annotations

import cProfile
import importlib
import io
import pstats
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import speed_check as sc

from fastforks._core.bench import BenchSize, bench_inputs

ref, sizes = sys.argv[1], [tuple(int(v) for v in s.split("x")) for s in sys.argv[2:]]
spec = sc.jobs([ref], ["portable"])[0]
m = importlib.import_module(f"fastforks.{spec['task']}").load(ref)
torch.cuda.synchronize()
print(f"### {ref} mode={m.backend.mode} dtype={m.backend.dtype} cudnn.benchmark={torch.backends.cudnn.benchmark}")
for h, w in sizes:
    args, kw = bench_inputs(m, BenchSize(h, w, sc.VIEWS.get(ref, 8)))
    torch.cuda.synchronize()
    ts = []
    for i in range(3):
        pr = cProfile.Profile() if i == 0 else None
        t = time.perf_counter()
        if pr:
            pr.enable()
        with torch.inference_mode():
            m(*args, **kw)
        torch.cuda.synchronize()
        if pr:
            pr.disable()
        ts.append(1e3 * (time.perf_counter() - t))
        if pr:
            s = io.StringIO()
            pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(14)
            top = [ln for ln in s.getvalue().splitlines() if ln.strip()[:1].isdigit()]
    print(f"## {h}x{w} calls ms: {[round(v, 1) for v in ts]} (call 1 under cProfile)")
    print("\n".join(top))
