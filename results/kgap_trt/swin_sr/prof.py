"""Kernels-mode time + top CUDA kernels of one ref at one size (graphs off for the profile).

usage: prof.py REF H W
"""
import collections, json, statistics, subprocess, sys, time, warnings
import torch, fastforks
from torch.profiler import profile, ProfilerActivity
from fastforks._core.bench import BenchSize, bench_inputs
warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])


def med(fn, n=5, k=2):
    r = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(k): fn()
        torch.cuda.synchronize(); r.append((time.perf_counter() - t) / k * 1e3)
    return statistics.median(r)


commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
m = fastforks.load(ref, mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(h, w, 1))
with torch.inference_mode():
    for _ in range(3): m(*args, **kw)
    torch.cuda.reset_peak_memory_stats()
    full = med(lambda: m(*args, **kw))
    print("TIMING", json.dumps({"ref": ref, "input": f"{h}x{w}", "full_ms": round(full, 3), "peak_alloc_mb": torch.cuda.max_memory_allocated() >> 20,
                                "commit": commit, "date": time.strftime("%Y-%m-%d"), "gpu": torch.cuda.get_device_name()}), flush=True)
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as p:
        m(*args, **kw); torch.cuda.synchronize()
    ev = collections.defaultdict(lambda: [0, 0.0])
    for e in p.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            s = ev[e.name[:120]]; s[0] += 1; s[1] += e.device_time_total / 1e3
    tot = sum(v[1] for v in ev.values())
    print(f"### {ref} total {tot:.3f} ms GPU, {sum(v[0] for v in ev.values())} launches")
    for k, (c, t) in sorted(ev.items(), key=lambda x: -x[1][1])[:40]:
        print(f"{t:8.3f} ms {c:4d}x {k}")
    print(p.key_averages().table(sort_by="self_device_time_total", row_limit=25, max_name_column_width=60))
