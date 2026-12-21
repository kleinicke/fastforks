"""GPU kernel time by kernel name, one kernels call of aanet-sceneflow (graphs off), card patched to list hitnet_conv
(ON=1). usage: prof.py H W"""
import os
import sys
import warnings

import torch
from torch.profiler import ProfilerActivity, profile

import fastforks
from fastforks._core import cards as _c
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")
if os.environ.get("ON"):
    _o = _c.ModelCard.kernel_libs_on
    _c.ModelCard.kernel_libs_on = lambda s, d: (*_o(s, d), "hitnet_conv")
h, w = int(sys.argv[1]), int(sys.argv[2])
m = fastforks.load("aanet-sceneflow", mode="kernels", device="cuda", cuda_graphs=False)
args, kw = bench_inputs(m, BenchSize(h, w, 8))
with torch.inference_mode():
    for _ in range(3):
        m(*args, **kw)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        m(*args, **kw)
        torch.cuda.synchronize()
ev = [e for e in p.key_averages() if e.device_time_total > 0]
tot = sum(e.device_time_total for e in ev)
print(f"ON={os.environ.get('ON')} total GPU {tot / 1e3:.2f} ms")
for e in sorted(ev, key=lambda e: -e.device_time_total)[:25]:
    print(f"{e.device_time_total / 1e3:8.3f} ms {e.count:4d}x {e.key[:110]}")
