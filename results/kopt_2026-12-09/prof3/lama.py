"""LaMa kernels: wall vs CUDA time per call, whether the CUDA graph captured, host time of the full call."""
import sys, time, statistics, torch
from fastforks import restoration
from fastforks.restoration._api import bench_inputs
from fastforks._core.bench import BenchSize
mode = sys.argv[1]
m = restoration.load("big-lama", mode=mode, device="cuda")
a, k = bench_inputs(m, BenchSize(512, 512))
r = m._runner
def t(f, n=20):
    ts = []
    for _ in range(n):
        torch.cuda.synchronize(); t0 = time.perf_counter(); f(); torch.cuda.synchronize(); ts.append(1e3 * (time.perf_counter() - t0))
    return statistics.median(ts[5:])
print(mode, "full call", round(t(lambda: m(*a, **k)), 2), "ms")
g = getattr(r, "graphs", None)
print("graphs:", g and {kk: v for kk, v in vars(g).items() if kk.startswith("_") and not callable(v) and not isinstance(v, (dict,)) and "Ordered" not in type(v).__name__})
if g is not None: print("entries", len(getattr(g, "_entries", getattr(g, "_cache", {})) or {}), "seen", dict(g._seen))
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
    for _ in range(3): m(*a, **k)
    torch.cuda.synchronize()
print(p.key_averages().table(sort_by="self_cpu_time_total", row_limit=18, max_name_column_width=70))
