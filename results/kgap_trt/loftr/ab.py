"""A/B row on the task's bench_inputs (sparse matchers: every tensor field of the first result saved): first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5, peak over resident; the edges
output saved to OUT for the exactness check. usage: ab.py REF H W OUT"""
import json
import statistics
import sys
import time
import warnings

import torch

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")
ref, h, w, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
torch.manual_seed(0)
t = time.perf_counter()
m = fastforks.load(ref, mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(h, w))
torch.cuda.synchronize()
load_s = time.perf_counter() - t
resident = torch.cuda.memory_allocated()
with torch.inference_mode():
    t = time.perf_counter()
    res = m(*args, **kw)
    r0 = res[0] if isinstance(res, list) else res
    y = {f: v for f in dir(r0) if not f.startswith("_") and isinstance(v := getattr(r0, f, None), torch.Tensor)}
    torch.cuda.synchronize()
    first = time.perf_counter() - t
    torch.save({k: v.cpu() for k, v in y.items()}, out)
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
print(json.dumps({"ref": ref, "input": f"{h}x{w}", "ms": round(statistics.median(meds) * 1e3, 3),
                  "rounds": [round(v * 1e3, 3) for v in meds], "first_call_s": round(first, 3), "load_s": round(load_s, 2),
                  "resident_mib": round(resident / 2**20), "peak_over_resident_mib": round(peak, 1)}))
