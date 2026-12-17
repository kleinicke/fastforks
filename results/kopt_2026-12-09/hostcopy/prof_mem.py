"""Host<->device copies and syncs of one call: memcpy kinds with their python stacks, wall vs GPU time.

python prof_mem.py REF MODE [H W]
"""
import sys
import time

import torch

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs

ref, mode = sys.argv[1], sys.argv[2]
h, w = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (None, None)
torch.manual_seed(0)
m = fastforks.load(ref, mode=mode, device="cuda")
size = BenchSize(h, w, 8) if h else None
args, kw = bench_inputs(m, size) if size else bench_inputs(m)
for _ in range(5):
    m(*args, **kw)
torch.cuda.synchronize()
ts = []
for _ in range(20):
    t = time.perf_counter(); m(*args, **kw); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
ts.sort()
acts = [torch.profiler.ProfilerActivity.CUDA, torch.profiler.ProfilerActivity.CPU]
with torch.profiler.profile(activities=acts, with_stack=True) as p:
    m(*args, **kw)
    torch.cuda.synchronize()
gpu = sum(e.device_time_total for e in p.key_averages() if e.device_type.name == "CUDA") / 1e3
print(f"== {ref} {mode}: wall median {ts[10]*1e3:.3f} ms")
rows = []
for e in p.key_averages(group_by_stack_n=8):
    k = e.key
    if "Memcpy" in k or "Synchronize" in k or k in ("cudaMemcpyAsync", "cudaStreamSynchronize", "aten::_local_scalar_dense", "aten::item", "aten::nonzero", "aten::pin_memory"):
        t = (e.device_time_total or e.cpu_time_total) / 1e3
        st = " | ".join(s.split("/")[-1] for s in e.stack[:8] if "fastforks" in s or "site-packages" not in s)
        rows.append((t, e.count, k, st))
rows.sort(reverse=True)
for r in rows[:30]:
    print(f"{r[0]:7.3f} ms {r[1]:4d}x {r[2][:40]:40s} {r[3][:260]}")
