"""Gap profile of one ref: shipped kernels wall (graphs as shipped) and eager wall (protocol: first call, 3 warm-ups,
peak reset, median of 3 rounds x median of 5), then an eager kernel census (CUDA time by kernel, by launching op).
usage: prof.py REF H W"""
import collections
import statistics
import sys
import time
import warnings

import torch
from torch.profiler import ProfilerActivity, profile

import fastforks
from fastforks._core import linux_graph_defaults as _g
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])


def timed(m, args, kw):
    t = time.perf_counter()
    m(*args, **kw)
    torch.cuda.synchronize()
    first = (time.perf_counter() - t) * 1e3
    for _ in range(3):
        m(*args, **kw)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    rounds = []
    for _ in range(3):
        ts = []
        for _ in range(5):
            torch.cuda.synchronize()
            t = time.perf_counter()
            m(*args, **kw)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t) * 1e3)
        rounds.append(statistics.median(ts))
    mb = 1 << 20
    return first, statistics.median(rounds), torch.cuda.max_memory_allocated() / mb, torch.cuda.max_memory_reserved() / mb


with torch.inference_mode():
    for label in ("shipped", "eager"):
        if label == "eager":  # no graph pin admitted (the cuda_graphs option is not on every card)
            _g.allows = lambda m, c=None: False
        m = fastforks.load(ref, mode="kernels", device="cuda")
        args, kw = bench_inputs(m, BenchSize(h, w))
        f, ms, a, r = timed(m, args, kw)
        print(f"## {ref} {h}x{w} {label}: first {f:.1f} ms, wall {ms:.3f} ms, peak alloc {a:.0f} reserved {r:.0f} MiB")
        if label == "eager":
            break
        del m
        torch.cuda.empty_cache()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        m(*args, **kw)
        torch.cuda.synchronize()
byk, cnt, byop = collections.Counter(), collections.Counter(), collections.Counter()
for e in p.events():
    for k in getattr(e, "kernels", []) or []:
        byop[e.name] += k.duration / 1e3
    if e.device_type == torch.autograd.DeviceType.CUDA:
        n = e.name[:100]
        byk[n] += e.device_time / 1e3
        cnt[n] += 1
print(f"eager GPU {sum(byk.values()):.3f} ms, {sum(cnt.values())} kernels")
for n, t in byk.most_common(30):
    print(f"{t:7.3f} ms {cnt[n]:4d}x {n}")
print("# by op")
for n, t in byop.most_common(15):
    print(f"{t:7.3f} ms {n}")
