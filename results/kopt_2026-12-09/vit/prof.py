"""Per-kernel CUDA time of one model call (torch profiler, after warm-up): python prof.py REF H W MODE [MODE ...].

Prints wall ms (median of 20 synchronized calls), peak alloc, and the top kernels by total CUDA time per call.
"""
import statistics
import sys
import time

import torch

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs

ref, h, w, *modes = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), *sys.argv[4:]
torch.manual_seed(0)
for mode in modes:
    m = fastforks.load(ref, mode=mode, device="cuda")
    args, kw = bench_inputs(m, BenchSize(h, w, 8))
    for _ in range(5):
        m(*args, **kw)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(20):
        t = time.perf_counter()
        m(*args, **kw)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1e3)
    peak = torch.cuda.max_memory_allocated() >> 20
    n = 5
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA, torch.profiler.ProfilerActivity.CPU]) as p:
        for _ in range(n):
            m(*args, **kw)
        torch.cuda.synchronize()
    agg = {}
    for e in p.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            k = e.name[:90]
            c, t = agg.get(k, (0, 0.0))
            agg[k] = (c + 1, t + e.device_time_total if hasattr(e, "device_time_total") else t + e.cuda_time_total)
    tot = sum(t for _, t in agg.values()) / n / 1e3
    print(f"== {ref} {mode} {h}x{w}: wall {statistics.median(ts):.3f} ms, gpu-busy {tot:.3f} ms, peak {peak} MB, kernels/call {sum(c for c, _ in agg.values()) / n:.0f}")
    api = {}
    for e in p.events():
        if e.device_type == torch.autograd.DeviceType.CPU and e.name.startswith("cuda") and ("Sync" in e.name or "Memcpy" in e.name or "HostAlloc" in e.name):
            c, t = api.get(e.name, (0, 0.0))
            api[e.name] = (c + 1, t + e.cpu_time_total)
    print("  host API per call: " + ", ".join(f"{k} {c / n:.1f}x {t / n / 1e3:.3f} ms" for k, (c, t) in sorted(api.items())))
    for k, (c, t) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:22]:
        print(f"  {t / n / 1e3:8.3f} ms  {c / n:5.1f}x  {k}")
    del m
    torch.cuda.empty_cache()
