"""SAM 3 kernels at the bench input H x W: GPU kernels (graph replays included) by total time.  usage: kprof.py H W [TOPN]"""
import collections
import sys
import warnings

import torch
from torch.profiler import ProfilerActivity, profile

import fastforks
from fastforks._core.bench import bench_inputs

warnings.filterwarnings("ignore")
h, w = int(sys.argv[1]), int(sys.argv[2])
topn = int(sys.argv[3]) if len(sys.argv) > 3 else 40
m = fastforks.load("sam3", mode="kernels", device="cuda")


class S:
    height, width = h, w


args, kw = bench_inputs(m, S)
with torch.inference_mode():
    for _ in range(4):
        m(*args, **kw)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        m(*args, **kw)
        torch.cuda.synchronize()
tot, cnt = collections.Counter(), collections.Counter()
for e in p.events():
    if e.device_type == torch.autograd.DeviceType.CUDA:
        tot[e.name] += e.device_time_total
        cnt[e.name] += 1
print(f"total GPU {sum(tot.values()) / 1e3:.2f} ms")
for name, t in tot.most_common(topn):
    print(f"{t / 1e3:7.3f} ms {cnt[name]:4d}x {name[:150]}")
