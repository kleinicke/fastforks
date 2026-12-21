"""Wall vs GPU time of XFeat stages at 768x1024 (median of 30 after warm-up). Capped unit, GPU lock.

    python results/xfeat_kspeed/stages.py MODE
"""

import statistics
import sys
import time

import torch

import fastforks.matching as task
from fastforks._core.bench import BenchSize, bench_inputs

mode = sys.argv[1]
m = task.load("xfeat", mode=mode, device="cuda")
args, kw = bench_inputs(m, BenchSize(768, 1024, 8))
xf = m._runner.net.xfeat  # noqa: SLF001
x = torch.rand(1, 3, 768, 1024, device="cuda")
feats = torch.nn.functional.normalize(torch.randn(4096, 64, device="cuda"), dim=-1)
stages = {
    "net": lambda: xf.net(x),
    "detectAndCompute": lambda: xf.detectAndCompute(x),
    "match": lambda: xf.match(feats, feats.flip(0), min_cossim=-1),
    "full": lambda: m(*args, **kw),
}
with torch.inference_mode():
    for name, f in stages.items():
        for _ in range(5):
            f()
        walls, gpus, evs = [], [], []
        for _ in range(30):
            torch.cuda.synchronize()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t = time.perf_counter()
            a.record()
            f()
            b.record()
            host = time.perf_counter() - t
            torch.cuda.synchronize()
            walls.append((time.perf_counter() - t) * 1e3)
            gpus.append(host * 1e3)
            evs.append(a.elapsed_time(b))
        print(f"{mode} {name}: wall {statistics.median(walls):.3f} ms, host-issue {statistics.median(gpus):.3f} ms, events {statistics.median(evs):.3f} ms")
