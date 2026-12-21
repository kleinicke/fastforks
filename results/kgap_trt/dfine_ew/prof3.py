"""Kernels-mode CUDA-graph replay profile of one DETR-family ref (shipped state): GPU kernels by name, summed time,
kernel-time total vs wall. usage: prof3.py REF H W"""
import sys, time, warnings
import torch, fastforks
from torch.profiler import profile, ProfilerActivity
from fastforks._core.bench import BenchSize, bench_inputs
warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
m = fastforks.load(ref, mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(h, w, 1))
with torch.inference_mode():
    for _ in range(20): m(*args, **kw)
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(50): m(*args, **kw)
    torch.cuda.synchronize(); wall = (time.perf_counter() - t) / 50 * 1e3
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(5): m(*args, **kw)
        torch.cuda.synchronize()
evs = [e for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA]
agg = {}
for e in evs:
    k = e.name[:110]; a = agg.setdefault(k, [0.0, 0]); a[0] += e.device_time / 5; a[1] += 1
tot = sum(a[0] for a in agg.values()) / 1e3
print(f"### {ref} {h}x{w} wall {wall:.3f} ms, kernel sum {tot:.3f} ms, {sum(a[1] for a in agg.values())//5} kernels/call")
for k, (us, n) in sorted(agg.items(), key=lambda x: -x[1][0])[:50]:
    print(f"{us/1e3:7.3f} {n//5:4d}x {k}")
