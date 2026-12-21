"""A/B of the R-CNN kernels input step: portable `prepare` + cast vs `detr_ops.prepare` (bit-exact).

usage: ab_input.py REF H W
Kernels mode, bench inputs, median of 7 x 5 calls, order base / new twice in one process (eager).
"""
import json, statistics, subprocess, sys, time, warnings
import torch, fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.detection.models.rcnn import model as rm
warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
NEW = rm.Kernels._network_input
VARS = ("base", "new")


def med(fn, n=7, k=5):
    r = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(k): fn()
        torch.cuda.synchronize(); r.append((time.perf_counter() - t) / k * 1e3)
    return statistics.median(r)


commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
m = fastforks.load(ref, mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(h, w, 1))
outs = {}
with torch.inference_mode():
    for var in VARS + VARS:
        rm.Kernels._network_input = NEW if var == "new" else rm._Rcnn._network_input
        for _ in range(5): m(*args, **kw)
        torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        ms = med(lambda: m(*args, **kw))
        o = m(*args, **kw); outs[var] = o
        print("AB", json.dumps({"ref": ref, "input": f"{h}x{w}", "var": var, "ms": round(ms, 3),
                                "peak_alloc_mb": torch.cuda.max_memory_allocated() >> 20,
                                "peak_reserved_mb": torch.cuda.max_memory_reserved() >> 20, "n_det": int(o.scores.numel()),
                                "commit": commit + "+wt", "date": time.strftime("%Y-%m-%d"), "gpu": torch.cuda.get_device_name()}), flush=True)
    a, b = outs["base"], outs["new"]
    same = a.scores.numel() == b.scores.numel() and bool((a.scores == b.scores).all()) and bool((a.boxes == b.boxes).all())
    print("OUT_DIFF", json.dumps({"ref": ref, "input": f"{h}x{w}", "n_det": [a.scores.numel(), b.scores.numel()], "identical": same}))
