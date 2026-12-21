"""omni-dc kernels at H x W (bench input): CUDA time per (aten op, input shapes), top N; and kernel names per conv shape.
usage: op_prof.py H W [TOPN]"""
import sys
import warnings

import torch
from torch.profiler import ProfilerActivity, profile

import fastforks
from fastforks._core.bench import bench_inputs

warnings.filterwarnings("ignore")
h, w = int(sys.argv[1]), int(sys.argv[2])
topn = int(sys.argv[3]) if len(sys.argv) > 3 else 40
m = fastforks.load("omni-dc", mode="kernels", device="cuda")


class S:
    height, width = h, w


args, kw = bench_inputs(m, S)
with torch.inference_mode():
    for _ in range(3):
        m(*args, **kw)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as p:
        m(*args, **kw)
        torch.cuda.synchronize()
ka = p.key_averages(group_by_input_shape=True)
rows = sorted(ka, key=lambda e: -e.device_time_total)
print(f"{'cuda ms':>8} {'self':>7} {'n':>4}  op  shapes")
seen = 0
for e in rows:
    if not e.key.startswith("aten::") or e.key in ("aten::convolution", "aten::_convolution"):
        continue
    print(f"{e.device_time_total / 1e3:8.2f} {e.self_device_time_total / 1e3:7.2f} {e.count:4d}  {e.key}  {str(e.input_shapes)[:160]}")
    seen += 1
    if seen >= topn:
        break
