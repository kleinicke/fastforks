"""Kernels-mode timing (first call, 3 warm-ups, median of 3 rounds x median of 5, peak over resident) and the top GPU
kernels of one call; the task's bench_inputs (any task). usage: bprof.py REF [MODE] [H W] [TOPN]"""
import statistics
import sys
import time
import warnings
from collections import defaultdict

import torch
from torch.profiler import ProfilerActivity, profile

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")
ref = sys.argv[1]
mode = sys.argv[2] if len(sys.argv) > 2 else "kernels"
h, w = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (1080, 1920)
topn = int(sys.argv[5]) if len(sys.argv) > 5 else 25
torch.manual_seed(0)
m = fastforks.load(ref, mode=mode, device="cuda")
args, kw = bench_inputs(m, BenchSize(h, w))
with torch.inference_mode():
    t = time.perf_counter()
    out = m(*args, **kw)
    torch.cuda.synchronize()
    first = time.perf_counter() - t
    for _ in range(3):
        m(*args, **kw)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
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
    peak = (torch.cuda.max_memory_allocated() - base) / 2**20
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        m(*args, **kw)
        torch.cuda.synchronize()
agg = defaultdict(lambda: [0.0, 0])
for e in p.events():
    if e.device_type.name == "CUDA":
        agg[e.name][0] += e.device_time_total / 1e3
        agg[e.name][1] += 1
tot = sum(v[0] for v in agg.values())
n = sum(v[1] for v in agg.values())
print(f"{ref} {mode} {h}x{w}: {statistics.median(meds) * 1e3:.2f} ms, first call {first:.2f} s, peak over resident {peak:.0f} MiB;"
      f" kernel sum {tot:.2f} ms, {n} launches")
for k, (ms, c) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:topn]:
    print(f"  {ms:7.3f} {c:4d}x {k[:150]}")
