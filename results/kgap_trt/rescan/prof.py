"""Model timing (the task's fastforks bench input at H x W): first call, 3 warm-ups, median
of 3 rounds x median of 5, peak over resident; then the top GPU kernels of one call.
usage: prof.py REF MODE H W [TOPN] [OUT.pt]  (TOPN 0: no profile)"""
import json
import statistics
import sys
import time
import warnings
from collections import defaultdict

import torch
from torch.profiler import ProfilerActivity, profile

import fastforks
from fastforks._core.bench import bench_inputs

warnings.filterwarnings("ignore")
ref, mode, h, w = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
topn = int(sys.argv[5]) if len(sys.argv) > 5 else 25
t = time.perf_counter()
m = fastforks.load(ref, mode=mode, device="cuda")
torch.cuda.synchronize()
load_s = time.perf_counter() - t
resident = torch.cuda.memory_allocated()


class S:
    height, width = h, w


args, kw = bench_inputs(m, S)
with torch.inference_mode():
    t = time.perf_counter()
    out = m(*args, **kw)
    torch.cuda.synchronize()
    first = time.perf_counter() - t
    if len(sys.argv) > 6:  # every output tensor, flattened into one float32 vector (cmp.py)
        y = next((getattr(out, k) for k in ("labels", "mask", "features", "depth", "flow", "image") if getattr(out, k, None) is not None), out)
        ts = [y] if isinstance(y, torch.Tensor) else list(y)
        torch.save(torch.cat([t.float().flatten().cpu() for t in ts if isinstance(t, torch.Tensor)]), sys.argv[6])
    for _ in range(3):
        m(*args, **kw)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    meds = []
    for _ in range(3):
        ts = []
        for _ in range(5):
            torch.cuda.synchronize()
            t = time.perf_counter()
            m(*args, **kw)
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        meds.append(statistics.median(ts))
    peak = (torch.cuda.max_memory_allocated() - resident) / 2**20
    print(json.dumps({"ref": ref, "mode": mode, "input": f"{h}x{w}", "ms": round(statistics.median(meds) * 1e3, 3),
                      "rounds": [round(v * 1e3, 3) for v in meds], "first_call_s": round(first, 3),
                      "load_s": round(load_s, 2), "resident_mib": round(resident / 2**20),
                      "peak_over_resident_mib": round(peak, 1)}))
    if topn:
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            m(*args, **kw)
            torch.cuda.synchronize()
        agg = defaultdict(lambda: [0.0, 0])
        for e in p.events():
            if e.device_type.name == "CUDA":
                a = agg[e.name[:110]]
                a[0] += e.device_time_total if hasattr(e, "device_time_total") else e.cuda_time_total
                a[1] += 1
        tot = sum(v[0] for v in agg.values())
        print(f"GPU total {tot / 1e3:.2f} ms, {sum(v[1] for v in agg.values())} kernels")
        for k, (us, n) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:topn]:
            print(f"{us / 1e3:8.2f} ms {n:5d}x  {k}")
