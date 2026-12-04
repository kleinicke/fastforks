"""One variant of a process-level A/B: the source tree on PYTHONPATH is the variant (base: `git archive` of the base
commit's src/, new: the working tree).

usage: ab_proc.py REF H W VAR OUT.pt    (kernels mode, bench inputs, eager; median of 7 x 5 calls; saves the output)
       ab_proc.py --compare A.pt B.pt
"""
import json, statistics, sys, time, warnings
import torch
warnings.filterwarnings("ignore")
if sys.argv[1] == "--compare":
    a, b = torch.load(sys.argv[2]), torch.load(sys.argv[3])
    d = (a.float() - b.float()).abs()
    print("OUT", json.dumps({"equal": torch.equal(a, b), "max_px": float(d.max()), "mean_px": float(d.mean()),
                             "p99_px": float(d.flatten().kthvalue(int(0.99 * d.numel())).values)}), flush=True)
    sys.exit()
import fastforks
from fastforks._core.bench import BenchSize, bench_inputs
ref, h, w, var, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
m = fastforks.load(ref, mode="kernels", device="cuda", cuda_graphs=False)
args, kw = bench_inputs(m, BenchSize(h, w, 1))
call = lambda: m(*args, **kw).disparity
with torch.inference_mode():
    for _ in range(5): call()
    torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    r = []
    for _ in range(7):
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(5): call()
        torch.cuda.synchronize(); r.append((time.perf_counter() - t) / 5 * 1e3)
    torch.save(call().cpu(), out)
print("AB", json.dumps({"ref": ref, "input": f"1x{h}x{w}", "var": var, "src": fastforks.__file__.split("/src/")[0][-40:],
                        "ms": round(statistics.median(r), 3), "peak_alloc_mb": torch.cuda.max_memory_allocated() >> 20,
                        "peak_reserved_mb": torch.cuda.max_memory_reserved() >> 20, "date": time.strftime("%Y-%m-%d"),
                        "gpu": torch.cuda.get_device_name()}), flush=True)
