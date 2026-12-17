"""ema-vfi window gathers, default load (CUDA graphs on): base (`_gathers` -> None, the pad/roll/partition path)
vs new, A B A B with a fresh model each; median of 9 x 5 calls; peak allocated / reserved over the run.

usage: bench_graph.py REF H W
"""
import json, statistics, subprocess, sys, time, warnings
import torch, fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.interpolation.models.ema_vfi import model as em
warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
NEW = em._gathers
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
outs = {}
for var in ("base", "new", "base", "new"):
    em._gathers = NEW if var == "new" else (lambda *a: None)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    m = fastforks.load(ref, mode="kernels", device="cuda")
    args, kw = bench_inputs(m, BenchSize(h, w, 1))
    with torch.inference_mode():
        for _ in range(5): o = m(*args, **kw)
        r = []
        for _ in range(9):
            torch.cuda.synchronize(); t = time.perf_counter()
            for _ in range(5): o = m(*args, **kw)
            torch.cuda.synchronize(); r.append((time.perf_counter() - t) / 5 * 1e3)
    f = o["frame"] if isinstance(o, dict) else o.frame
    outs[var] = f.float().clone()
    print("BENCH", json.dumps({"ref": ref, "input": f"1x{h}x{w}", "var": var, "ms": round(statistics.median(r), 3),
                               "peak_alloc_mb": torch.cuda.max_memory_allocated() >> 20,
                               "peak_reserved_mb": torch.cuda.max_memory_reserved() >> 20, "commit": commit + "+gathers",
                               "date": time.strftime("%Y-%m-%d"), "gpu": torch.cuda.get_device_name()}), flush=True)
    del m, o, f
print("OUT_DIFF", ref, (outs["base"] - outs["new"]).abs().max().item(), flush=True)
