"""Host-side profile of one XFeat mode at 768x1024 (cProfile over 20 calls after warm-up). Capped unit, GPU lock.

    python results/xfeat_kspeed/hostprof.py MODE [REF]
"""

import cProfile
import pstats
import sys
import time

import torch

import fastforks.matching as task
from fastforks._core.bench import BenchSize, bench_inputs

mode = sys.argv[1]
ref = sys.argv[2] if len(sys.argv) > 2 else "xfeat"
m = task.load(ref, mode=mode, device="cuda")
args, kw = bench_inputs(m, BenchSize(768, 1024, 8))
for _ in range(5):
    m(*args, **kw)
torch.cuda.synchronize()
t = time.perf_counter()
for _ in range(20):
    m(*args, **kw)
torch.cuda.synchronize()
print("wall ms", (time.perf_counter() - t) / 20 * 1e3)
graphs = getattr(m._runner, "graphs", None)  # noqa: SLF001
print("graphs", graphs.cache.__dict__ if graphs is not None and graphs.cache is not None else None)
pr = cProfile.Profile()
pr.enable()
for _ in range(20):
    m(*args, **kw)
torch.cuda.synchronize()
pr.disable()
pstats.Stats(pr).sort_stats("tottime").print_stats(25)
