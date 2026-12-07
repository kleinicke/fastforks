"""LOG 209: per-kernel GPU time (torch.profiler, CUPTI) of one whole kernels-mode call, without / with dw_conv.
usage: prof2.py REF H W (EXTRA env as in ab.py)"""
import os
import sys
import warnings

import torch
from torch.profiler import ProfilerActivity, profile

import fastforks
from fastforks._core import cards as _c
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
extra = tuple(x for x in os.environ.get("EXTRA", "").split(",") if x)
_o = _c.ModelCard.kernel_libs_on
_c.ModelCard.kernel_libs_on = lambda s, d: (*_o(s, d), *extra)
m = fastforks.load(ref, mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(h, w, 8))
with torch.inference_mode():
    for _ in range(5):
        m(*args, **kw)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(10):
            m(*args, **kw)
        torch.cuda.synchronize()
per = {}
for e in p.events():
    if e.device_type.name == "CUDA":
        per.setdefault(e.name[:50], []).append(e.device_time)
tot = sum(sum(v) for v in per.values()) / 10
print(f"== {ref} {h}x{w} extra={extra} total kernel us per call {tot:.1f}")
for n, v in sorted(per.items(), key=lambda kv: -sum(kv[1])):
    print(f"{sum(v) / 10:9.1f} us  {len(v) / 10:5.1f} calls  {n}")
