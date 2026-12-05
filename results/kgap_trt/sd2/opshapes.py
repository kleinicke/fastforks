"""aten ops of one kernels call grouped by (name, input shapes), with their CUDA time. usage: opshapes.py REF H W [TOPN] [FILTER]"""
import sys
import warnings
from collections import defaultdict

import torch
from torch.profiler import ProfilerActivity, profile

import fastforks

warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
topn = int(sys.argv[4]) if len(sys.argv) > 4 else 40
flt = sys.argv[5].split(",") if len(sys.argv) > 5 else None
torch.manual_seed(0)
img = torch.rand(1, 3, h, w, device="cuda")
m = fastforks.load(ref, mode="kernels", device="cuda")
with torch.inference_mode():
    for _ in range(3):
        m(img)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as p:
        m(img)
        torch.cuda.synchronize()
agg = defaultdict(lambda: [0.0, 0])
for e in p.key_averages(group_by_input_shape=True):
    if flt and not any(f in e.key for f in flt):
        continue
    t = e.self_device_time_total / 1e3
    if t > 0:
        agg[(e.key, str(e.input_shapes)[:160])] = [t, e.count]
for (k, s), (ms, c) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:topn]:
    print(f"{ms:7.3f} {c:4d}x {k[:40]:40s} {s}")
