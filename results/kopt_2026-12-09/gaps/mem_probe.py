"""Where the kernels-mode reserved memory of a detector goes: phases, graphs on/off, segments per pool."""
import collections, json, os, sys, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from fastforks import detection
from fastforks._core.bench import BenchSize, bench_inputs

ref, mode, graphs = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
torch.manual_seed(0)
m = detection.load(ref, mode=mode, device="cuda", cuda_graphs=graphs) if mode != "portable" else detection.load(ref, mode=mode, device="cuda")
args, kw = bench_inputs(m, BenchSize(800, 1344, 1))
mb = lambda b: round(b / 2**20, 1)
def st(tag):
    torch.cuda.synchronize()
    segs = torch.cuda.memory_snapshot()
    pools = collections.Counter()
    for s in segs:
        pools[str(s.get("segment_pool_id", "?"))] += s["total_size"]
    print(json.dumps({"ref": ref, "mode": mode, "graphs": graphs, "phase": tag, "alloc": mb(torch.cuda.memory_allocated()),
        "reserved": mb(torch.cuda.memory_reserved()), "peak_alloc": mb(torch.cuda.max_memory_allocated()),
        "pools": {k: mb(v) for k, v in pools.items()}}), flush=True)
st("load")
m(*args, **kw); st("first")
for _ in range(3): m(*args, **kw)
st("warm")
torch.cuda.reset_peak_memory_stats()
ts = []
for _ in range(15):
    torch.cuda.synchronize(); t = time.perf_counter(); m(*args, **kw); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
st("timed")
ts.sort(); print(json.dumps({"ref": ref, "graphs": graphs, "ms": round(ts[7] * 1e3, 3)}))
