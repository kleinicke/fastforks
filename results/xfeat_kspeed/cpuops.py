"""Host (CPU) time per aten op / runtime call of one XFeat mode at 768x1024 (torch.profiler, 10 calls). GPU lock.

    python results/xfeat_kspeed/cpuops.py MODE
"""

import sys

import torch
from torch.profiler import ProfilerActivity, profile

import fastforks.matching as task
from fastforks._core.bench import BenchSize, bench_inputs

m = task.load("xfeat", mode=sys.argv[1], device="cuda")
args, kw = bench_inputs(m, BenchSize(768, 1024, 8))
for _ in range(5):
    m(*args, **kw)
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CPU]) as prof:
    for _ in range(10):
        m(*args, **kw)
    torch.cuda.synchronize()
rows = [e for e in prof.key_averages() if e.key.startswith(("aten::", "cuda", "Memcpy"))]
for e in sorted(rows, key=lambda e: -e.self_cpu_time_total)[:40]:
    print(f"{e.self_cpu_time_total / 10:8.1f} us/call  x{e.count / 10:5.1f}  {e.key}")
