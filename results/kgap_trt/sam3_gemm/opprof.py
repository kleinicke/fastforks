"""SAM 3 kernels at the bench input H x W: top aten ops by self GPU time with input shapes and the top Python frames.
usage: opprof.py H W [TOPN]"""
import sys
import warnings

import torch
from torch.profiler import ProfilerActivity, profile

import fastforks
from fastforks._core.bench import bench_inputs

warnings.filterwarnings("ignore")
h, w = int(sys.argv[1]), int(sys.argv[2])
topn = int(sys.argv[3]) if len(sys.argv) > 3 else 30
m = fastforks.load("sam3", mode="kernels", device="cuda")


class S:
    height, width = h, w


args, kw = bench_inputs(m, S)
with torch.inference_mode():
    for _ in range(4):
        m(*args, **kw)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True, with_stack=True) as p:
        m(*args, **kw)
        torch.cuda.synchronize()
ka = p.key_averages(group_by_input_shape=True, group_by_stack_n=6)
rows = sorted(ka, key=lambda e: -e.self_device_time_total)[:topn]
for e in rows:
    stack = " < ".join(s.split("/")[-1] for s in e.stack[:6] if "fastforks" in s or "sam3" in s)
    print(f"{e.self_device_time_total / 1e3:7.2f} ms {e.count:4d}x {e.key[:40]:40s} {str(e.input_shapes)[:110]}")
    print(f"          {stack[:300]}")
