"""Volume model: CUDA self time per (aten op, input shapes) of one call. usage: op_prof.py REF MODE H W [TOPN]"""
import sys
import warnings

import torch
from torch.profiler import ProfilerActivity, profile

import fastforks
from fastforks.volume._api import bench_inputs

warnings.filterwarnings("ignore")
ref, mode, h, w = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
topn = int(sys.argv[5]) if len(sys.argv) > 5 else 40
m = fastforks.load(ref, mode=mode, device="cuda")


class S:
    height, width = h, w


args, kw = bench_inputs(m, S)
with torch.inference_mode():
    for _ in range(2):
        m(*args, **kw)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as p:
        m(*args, **kw)
        torch.cuda.synchronize()
rows = sorted(p.key_averages(group_by_input_shape=True), key=lambda e: -e.self_device_time_total)
print(f"{'self ms':>8} {'n':>4}  op  shapes")
for e in rows[:topn]:
    print(f"{e.self_device_time_total / 1e3:8.2f} {e.count:4d}  {e.key[:60]}  {str(e.input_shapes)[:200]}")
