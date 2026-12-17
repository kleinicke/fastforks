"""Tracking A/B row (bench_inputs at H x W): first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5, peak
over resident; tracks + visibility saved to OUT for the exactness check. usage: ab_track.py REF H W OUT"""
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
t = time.perf_counter()
m = fastforks.load(ref, mode="kernels", device="cuda")
torch.cuda.synchronize()
load_s = time.perf_counter() - t
a, k = bench_inputs(m, BenchSize(h, w, 1))
resident = torch.cuda.memory_allocated()
with torch.inference_mode():
    t = time.perf_counter()
    res = m(*a, **k)
    torch.cuda.synchronize()
    first = time.perf_counter() - t
    torch.save(torch.cat([res.tracks.float().flatten(), res.visibility.float().flatten()]).cpu(), out)
    for _ in range(3):
        m(*a, **k)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    meds = []
    for _ in range(3):
        ts = []
        for _ in range(5):
            torch.cuda.synchronize()
            t = time.perf_counter()
            m(*a, **k)
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        meds.append(statistics.median(ts))
peak = (torch.cuda.max_memory_allocated() - resident) / 2**20
print(json.dumps({"ref": ref, "input": f"{h}x{w}", "ms": round(statistics.median(meds) * 1e3, 3),
                  "rounds": [round(v * 1e3, 3) for v in meds], "first_call_s": round(first, 3), "load_s": round(load_s, 2),
                  "resident_mib": round(resident / 2**20), "peak_over_resident_mib": round(peak, 1)}))
