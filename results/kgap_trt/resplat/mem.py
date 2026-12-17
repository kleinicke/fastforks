"""Peak-memory probe: REF H W MODE... on the task's bench_inputs: resident, absolute peak allocated / reserved, ms
(first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5). usage: mem.py REF H W MODE [MODE ...]"""

import gc
import json
import statistics
import sys
import time
import warnings

import torch

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
for mode in sys.argv[4:]:
    torch.manual_seed(0)
    m = fastforks.load(ref, mode=mode, device="cuda")
    args, kw = bench_inputs(m, BenchSize(h, w))
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated()
    with torch.inference_mode():
        m(*args, **kw)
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
    print(json.dumps({"ref": ref, "mode": mode, "input": f"{h}x{w}", "ms": round(statistics.median(meds) * 1e3, 3),
                      "resident_mib": round(resident / 2**20), "peak_alloc_mib": round(torch.cuda.max_memory_allocated() / 2**20),
                      "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20)}), flush=True)
    del m, args, kw
    gc.collect()
    torch.cuda.empty_cache()
