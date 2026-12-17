"""Top aten ops by self CUDA time (eager, no graph): python prof_k.py REF H W MODE"""
import sys

import torch

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs

ref, h, w, mode = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
m = fastforks.load(ref, mode=mode, device="cuda", cuda_graphs=False)
args, kw = bench_inputs(m, BenchSize(h, w, 8))
for _ in range(5):
    m(*args, **kw)
torch.cuda.synchronize()
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA, torch.profiler.ProfilerActivity.CPU], record_shapes=True) as p:
    m(*args, **kw)
    torch.cuda.synchronize()
rows = [(e.self_device_time_total / 1e3, e.count, e.key, str(e.input_shapes)[:120]) for e in p.key_averages(group_by_input_shape=True) if e.self_device_time_total > 50 and e.key.startswith(("aten::", "ema", "cu"))]
rows.sort(reverse=True)
print(f"== {ref} {mode}: total self {sum(r[0] for r in rows):.3f} ms")
for r in rows[:30]:
    print(f"{r[0]:7.3f} ms {r[1]:3d}x {r[2]:28s} {r[3]}")
print("-- kernels")
ks = sorted(((e.self_device_time_total / 1e3, e.count, e.key[:110]) for e in p.key_averages() if e.device_type == torch.autograd.DeviceType.CUDA), reverse=True)
print(f"total kernels {sum(k[0] for k in ks):.3f} ms")
for k in ks[:25]:
    print(f"{k[0]:7.3f} ms {k[1]:3d}x {k[2]}")
