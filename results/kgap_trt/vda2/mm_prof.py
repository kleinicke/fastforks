"""VDA-s kernels: capture the 4 motion-module inputs of one 32-frame window, time each module (median of 5)
and list its top GPU kernels. usage: mm_prof.py REF H W [TOPN]"""
import statistics
import sys
import warnings
from collections import defaultdict

import torch
from torch.profiler import ProfilerActivity, profile

import fastforks
from fastforks.depth.models.video_depth_anything import model as vm

warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
topn = int(sys.argv[4]) if len(sys.argv) > 4 else 15
m = fastforks.load(ref, mode="kernels", device="cuda")
cap = []
orig = vm._TemporalHead._temporal


def hook(self, i, x):
    cap.append((self, i, x.clone()))
    return orig(self, i, x)


vm._TemporalHead._temporal = hook
x = torch.rand((32, 3, h, w), device="cuda")
with torch.inference_mode():
    m.video(x)
    vm._TemporalHead._temporal = orig
    cap = cap[:4]
    tot = 0.0
    for head, i, inp in cap:
        for _ in range(3):
            orig(head, i, inp)
        ts = []
        for _ in range(5):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); orig(head, i, inp); b.record(); torch.cuda.synchronize()
            ts.append(a.elapsed_time(b))
        ms = statistics.median(ts); tot += ms
        print(f"motion {i}: in {tuple(inp.shape)} {ms:.2f} ms")
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            orig(head, i, inp); torch.cuda.synchronize()
        agg = defaultdict(lambda: [0.0, 0])
        for e in p.events():
            if e.device_type.name == "CUDA":
                v = agg[e.name[:100]]; v[0] += e.device_time_total; v[1] += 1
        for k, (us, n) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:topn]:
            print(f"   {us / 1e3:7.2f} ms {n:4d}x {k}")
    print(f"motion total {tot:.2f} ms per window")
