"""gem-x-body: aten ops by input shape (device time) of one call after warm-up. usage: ops.py MODE H W [TOPN]"""
import os
import sys
import warnings

import torch
from torch.profiler import ProfilerActivity, profile

import fastforks
from fastforks._core.bench import bench_inputs

warnings.filterwarnings("ignore")
mode, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
topn = int(sys.argv[4]) if len(sys.argv) > 4 else 45
m = fastforks.load("gem-x-body", mode=mode, device="cuda")
m._runner.body.fit.fast = os.environ.get("FIT") == "1"  # soma_fit gate


class S:
    height, width = h, w


args, kw = bench_inputs(m, S)
with torch.inference_mode():
    for _ in range(4):
        m(*args, **kw)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as p:
        m(*args, **kw)
        torch.cuda.synchronize()
print(p.key_averages(group_by_input_shape=True).table(sort_by="device_time_total", row_limit=topn, max_name_column_width=40, max_shapes_column_width=90))
