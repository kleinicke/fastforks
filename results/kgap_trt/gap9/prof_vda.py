"""Video Depth Anything clip timing: m.video(CUDA [L, 3, H, W] in [0, 1]), first call, 3 warm-ups, peak reset,
median of 3 rounds x median of 5; then the top GPU kernels of one call. usage: prof_vda.py REF L H W [TOPN] [OUT.pt]"""
import json
import statistics
import sys
import time
import warnings
from collections import defaultdict

import torch
from torch.profiler import ProfilerActivity, profile

import fastforks

warnings.filterwarnings("ignore")
ref, n, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
topn = int(sys.argv[5]) if len(sys.argv) > 5 else 25
m = fastforks.load(ref, mode="kernels", device="cuda")
resident = torch.cuda.memory_allocated()
g = torch.Generator(device="cuda").manual_seed(0)
x = torch.rand((n, 3, h, w), device="cuda", generator=g)
x = torch.nn.functional.avg_pool2d(x, 9, 1, 4)  # smooth frames: less degenerate than white noise
x = x + 0.05 * torch.arange(n, device="cuda").view(n, 1, 1, 1) / n
x = x.clamp(0, 1)
resident = torch.cuda.memory_allocated()
with torch.inference_mode():
    t = time.perf_counter()
    y = m.video(x)
    y = next(getattr(y, k) for k in ("depth", "disparity", "inverse_depth") if getattr(y, k, None) is not None)
    torch.cuda.synchronize()
    first = time.perf_counter() - t
    if len(sys.argv) > 6:
        torch.save(y.float().cpu(), sys.argv[6])
    for _ in range(3):
        m.video(x)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    meds = []
    for _ in range(3):
        ts = []
        for _ in range(5):
            torch.cuda.synchronize()
            t = time.perf_counter()
            m.video(x)
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        meds.append(statistics.median(ts))
    peak = (torch.cuda.max_memory_allocated() - resident) / 2**20
    print(json.dumps({"ref": ref, "input": f"{n}x{h}x{w}", "ms": round(statistics.median(meds) * 1e3, 3),
                      "rounds": [round(v * 1e3, 3) for v in meds], "first_call_s": round(first, 3),
                      "peak_over_resident_mib": round(peak, 1),
                      "reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20)}))
    if topn:
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            m.video(x)
            torch.cuda.synchronize()
        agg = defaultdict(lambda: [0.0, 0])
        for e in p.events():
            if e.device_type.name == "CUDA":
                a = agg[e.name[:110]]
                a[0] += e.device_time_total
                a[1] += 1
        tot = sum(v[0] for v in agg.values())
        print(f"GPU total {tot / 1e3:.2f} ms, {sum(v[1] for v in agg.values())} kernels")
        for k, (us, c) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:topn]:
            print(f"{us / 1e3:8.2f} ms {c:5d}x  {k}")
