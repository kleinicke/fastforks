"""Load + steady-state memory of one ref: load time, peak alloc / reserved after load, first call and timed runs."""
import importlib, json, sys, time
import torch
from fastforks._core.bench import BenchSize, bench_inputs

fam, ref, mode, h, w = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
torch.manual_seed(0)
mb = lambda b: round(b / 2**20, 1)
torch.cuda.init(); torch.cuda.synchronize()
t = time.perf_counter()
m = importlib.import_module(f"fastforks.{fam}").load(ref, mode=mode, device="cuda")
torch.cuda.synchronize(); load_s = time.perf_counter() - t
row = {"ref": ref, "mode": mode, "load_s": round(load_s, 3), "load_peak_alloc": mb(torch.cuda.max_memory_allocated()),
       "load_reserved": mb(torch.cuda.memory_reserved()), "load_alloc": mb(torch.cuda.memory_allocated())}
args, kw = bench_inputs(m, BenchSize(h, w, 1))
torch.cuda.synchronize(); t = time.perf_counter(); m(*args, **kw); torch.cuda.synchronize()
row["first_s"] = round(time.perf_counter() - t, 3)
for _ in range(5): m(*args, **kw)
ts = []
for _ in range(20):
    torch.cuda.synchronize(); t = time.perf_counter(); m(*args, **kw); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
ts.sort()
row |= {"ms": round(ts[10] * 1e3, 3), "peak_alloc": mb(torch.cuda.max_memory_allocated()), "peak_reserved": mb(torch.cuda.max_memory_reserved())}
print(json.dumps(row), flush=True)
