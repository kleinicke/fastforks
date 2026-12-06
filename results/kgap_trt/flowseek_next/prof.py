"""flowseek-t kernels 1080p with fvm_conv + cutlass_conv listed (LOG 196/197 paths): top CUDA kernels and top aten ops
by input shape (torch.profiler, 3 calls). usage: prof.py [REF] [H W]"""
import collections
import sys
import warnings

import torch
from torch.profiler import ProfilerActivity, profile

import fastforks
from fastforks._core import cards as _c
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")
ref = sys.argv[1] if len(sys.argv) > 1 else "flowseek-t"
h, w = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (1080, 1920)
_o = _c.ModelCard.kernel_libs_on
_c.ModelCard.kernel_libs_on = lambda s, d: (*_o(s, d), "fvm_conv", "cutlass_conv")
m = fastforks.load(ref, mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(h, w, 1))
with torch.inference_mode():
    for _ in range(5):
        m(*args, **kw)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU], record_shapes=True) as p:
        for _ in range(3):
            m(*args, **kw)
        torch.cuda.synchronize()
kern = collections.defaultdict(lambda: [0.0, 0])
for e in p.events():
    if e.device_type.name == "CUDA":
        kern[e.name][0] += e.device_time_total / 3e3
        kern[e.name][1] += 1 / 3
tot = sum(v[0] for v in kern.values())
print(f"### {ref} {h}x{w} GPU {tot:.3f} ms/call, {sum(v[1] for v in kern.values()):.0f} launches")
for k, (t, n) in sorted(kern.items(), key=lambda kv: -kv[1][0])[:30]:
    print(f"{t:8.3f} ms {n:5.0f}x {k[:130]}")
print("### aten ops by shape (self device time)")
for e in sorted(p.key_averages(group_by_input_shape=True), key=lambda e: -e.self_device_time_total)[:45]:
    if e.key.startswith("aten::") and e.self_device_time_total > 0:
        print(f"{e.self_device_time_total / 3e3:8.3f} ms {e.count / 3:5.1f}x {e.key:24s} {str(e.input_shapes)[:120]}")
print({"gpu": torch.cuda.get_device_name(), "date": "2026-12-06"})
