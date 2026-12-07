"""OneFormer kernels 1080x1920: CPU ops with input shapes and CUDA time (top N, grouped by op + shapes), and the
stack (module path) of the fp32 attention calls. usage: shp.py REF H W"""
import sys
import warnings
from collections import defaultdict

import torch
from torch.profiler import ProfilerActivity, profile

import os

import fastforks
from fastforks._core import cards as _c
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")
if os.environ.get("SEGON"):
    _o = _c.ModelCard.kernel_libs_on
    _x = tuple(os.environ["SEGON"].split(","))
    _c.ModelCard.kernel_libs_on = lambda s, d: (*_o(s, d), *_x)
m = fastforks.load(sys.argv[1], mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(int(sys.argv[2]), int(sys.argv[3])))
with torch.inference_mode():
    for _ in range(3):
        m(*args, **kw)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True, with_stack=True) as p:
        m(*args, **kw)
        torch.cuda.synchronize()
agg = defaultdict(lambda: [0.0, 0, ""])
for e in p.events():
    if e.device_time_total > 0 and e.cpu_parent is None or (e.device_time_total > 0 and e.name.startswith("aten::") and e.cpu_parent is not None and not e.cpu_parent.name.startswith("aten::")):
        k = (e.name, str(e.input_shapes)[:160])
        a = agg[k]
        a[0] += e.device_time_total
        a[1] += 1
        if not a[2]:
            st = [s for s in (e.stack or []) if "fastforks" in s or "transformers" in s]
            a[2] = " < ".join(st[:4])
tot = sum(v[0] for v in agg.values())
print(f"total {tot/1e3:.2f} ms")
for (n, s), (us, c, st) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:45]:
    print(f"{us/1e3:8.2f} ms {c:4d}x {n} {s}\n      {st[:300]}")
