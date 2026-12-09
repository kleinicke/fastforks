"""Top CUDA kernels of one call. python prof_top.py REF MODE H W"""
import sys

import torch

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs

ref, mode, h, w = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
torch.manual_seed(0)
m = fastforks.load(ref, mode=mode, device="cuda")
args, kw = bench_inputs(m, BenchSize(h, w, 8))
for _ in range(5):
    m(*args, **kw)
torch.cuda.synchronize()
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
    m(*args, **kw)
    torch.cuda.synchronize()
ev = [e for e in p.key_averages() if e.device_type.name == "CUDA"]
tot = sum(e.device_time_total for e in ev) / 1e3
print(f"== {ref} {mode}: GPU {tot:.3f} ms")
for e in sorted(ev, key=lambda e: -e.device_time_total)[:25]:
    print(f"{e.device_time_total/1e3:7.3f} ms {e.count:4d}x {e.key[:150]}")
