"""Top GPU kernels of LoFTR's backbone alone (`features` on a [1, 1, H, W] grayscale pair, kernels mode).
usage: prof_bb.py REF H W"""
import sys
import warnings
from collections import defaultdict

import torch
from torch.profiler import ProfilerActivity, profile

import fastforks

warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
m = fastforks.load(ref, mode="kernels", device="cuda")
net = m._runner.net.loftr
torch.manual_seed(0)
g0, g1 = (torch.rand(1, 1, h, w, device="cuda").half() for _ in "ab")
with torch.inference_mode():
    for _ in range(3):
        net.features(g0, g1)
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(10):
        net.features(g0, g1)
    e.record()
    torch.cuda.synchronize()
    print(f"features {h}x{w}: {s.elapsed_time(e) / 10:.3f} ms")
    with profile(activities=[ProfilerActivity.CUDA], record_shapes=True) as p:
        net.features(g0, g1)
        torch.cuda.synchronize()
agg = defaultdict(lambda: [0.0, 0])
for ev in p.events():
    if ev.device_type.name == "CUDA":
        agg[ev.name][0] += ev.device_time / 1000
        agg[ev.name][1] += 1
for k, (t, c) in sorted(agg.items(), key=lambda x: -x[1][0])[:25]:
    print(f"{t:8.3f} {c:3d}x {k[:150]}")
