"""Top GPU kernels of LoFTR's fine transformer alone (`loftr_fine` on [M, 25, 128] fp16 windows, the model's weights).
usage: prof_fine.py REF M"""
import sys
import warnings
from collections import defaultdict

import torch
from torch.profiler import ProfilerActivity, profile

import fastforks

warnings.filterwarnings("ignore")
ref, n = sys.argv[1], int(sys.argv[2])
m = fastforks.load(ref, mode="kernels", device="cuda")
tr = m._runner.net.loftr.loftr_fine
torch.manual_seed(0)
f0 = torch.randn(n, 25, 128, device="cuda").half()
f1 = torch.randn(n, 25, 128, device="cuda").half()
with torch.inference_mode():
    for _ in range(3):
        tr(f0, f1)
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(10):
        tr(f0, f1)
    e.record()
    torch.cuda.synchronize()
    print(f"loftr_fine M={n}: {s.elapsed_time(e) / 10:.3f} ms")
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        tr(f0, f1)
        torch.cuda.synchronize()
agg = defaultdict(lambda: [0.0, 0])
for ev in p.events():
    if ev.device_type.name == "CUDA":
        agg[ev.name][0] += ev.device_time / 1000
        agg[ev.name][1] += 1
for k, (t, c) in sorted(agg.items(), key=lambda x: -x[1][0])[:25]:
    print(f"{t:8.3f} {c:3d}x {k[:150]}")
