"""flowseek-t kernels 1080p: GPU time of the relu / add / copy ops grouped by op and input shape (torch.profiler,
record_shapes, 3 calls). usage: prof_shapes.py [REF]"""
import collections
import sys
import warnings

import torch
from torch.profiler import ProfilerActivity, profile

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")
ref = sys.argv[1] if len(sys.argv) > 1 else "flowseek-t"
m = fastforks.load(ref, mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(1080, 1920, 1))
with torch.inference_mode():
    for _ in range(5):
        m(*args, **kw)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU], record_shapes=True) as p:
        for _ in range(3):
            m(*args, **kw)
        torch.cuda.synchronize()
agg = collections.defaultdict(lambda: [0.0, 0])
for e in p.key_averages(group_by_input_shape=True):
    if e.key.startswith("aten::") and e.device_time_total > 0 and e.key in (
        "aten::relu", "aten::relu_", "aten::clamp_min", "aten::clamp_min_", "aten::add", "aten::add_", "aten::copy_",
        "aten::to", "aten::_to_copy", "aten::cat", "aten::clamp", "aten::clamp_", "aten::contiguous",
    ):
        agg[(e.key, str(e.input_shapes)[:110])] = [e.device_time_total / 3e3, e.count / 3]
for (k, s), (t, n) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:40]:
    print(f"{t:8.3f} ms {n:5.1f}x {k:18s} {s}")
