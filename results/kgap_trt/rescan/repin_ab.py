"""Re-pin A/B: REF:HxW ... ; real admission timing (first call, 3 warm-ups, peak reset, median 3x5) + graph-on vs eager parity (PARITY=1)."""
import dataclasses, gc, json, os, statistics, sys, time, warnings
import numpy as np, torch, fastforks
from fastforks._core import linux_graph_defaults as g
from fastforks._core.bench import BenchSize, bench_inputs
warnings.filterwarnings("ignore")
orig = g.allows; st = {"n": 0}
def counting(m, c=None):
    r = orig(m, c); st["n"] += int(bool(r)); return r
def leaves(o):
    if torch.is_tensor(o): return [o.float().cpu().numpy()]
    if isinstance(o, np.ndarray): return [o.astype(float)]
    if dataclasses.is_dataclass(o): return [x for f in dataclasses.fields(o) for x in leaves(getattr(o, f.name))]
    if isinstance(o, (list, tuple)): return [x for e in o for x in leaves(e)]
    if isinstance(o, dict): return [x for e in o.values() for x in leaves(e)]
    return []
for spec in sys.argv[1:]:
    ref, size = spec.split(":"); h, w = map(int, size.split("x"))
    g.allows = counting; st["n"] = 0
    m = fastforks.load(ref, mode="kernels", device="cuda"); torch.cuda.synchronize()
    a, k = bench_inputs(m, BenchSize(h, w, 8)); resident = torch.cuda.memory_allocated()
    with torch.inference_mode():
        t = time.perf_counter(); o_on = m(*a, **k); torch.cuda.synchronize(); first = time.perf_counter() - t
        for _ in range(3): o_on = m(*a, **k)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); meds = []
        for _ in range(3):
            ts = []
            for _ in range(5):
                torch.cuda.synchronize(); t = time.perf_counter(); m(*a, **k); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
            meds.append(statistics.median(ts))
        o_on = m(*a, **k)
    peak = (torch.cuda.max_memory_allocated() - resident) / 2**20
    row = {"ref": ref, "input": size, "ms": round(statistics.median(meds) * 1e3, 3), "rounds": [round(v * 1e3, 3) for v in meds],
           "first_call_s": round(first, 3), "resident_mib": round(resident / 2**20), "peak_over_resident_mib": round(peak, 1),
           "peak_alloc_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1), "reserved_mib": round(torch.cuda.memory_reserved() / 2**20), "admitted_calls": st["n"]}
    if os.environ.get("PARITY"):
        A = leaves(o_on); m = None; gc.collect(); torch.cuda.empty_cache()
        g.allows = lambda m, c=None: False
        m = fastforks.load(ref, mode="kernels", device="cuda")
        with torch.inference_mode():
            for _ in range(4): o_off = m(*a, **k)
        B = leaves(o_off)
        row["graph_vs_eager_identical"] = len(A) == len(B) and all(x.shape == y.shape and np.array_equal(x, y, equal_nan=True) for x, y in zip(A, B))
        row["n_leaves"] = len(A)
    print(json.dumps(row), flush=True)
    m = None; gc.collect(); torch.cuda.empty_cache()
