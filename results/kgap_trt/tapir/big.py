"""Peak + time of tapir kernels on a longer video with more queries. usage: big.py REF FRAMES QUERIES"""
import sys, torch, statistics, time, warnings, json
warnings.filterwarnings("ignore")
import fastforks
from fastforks._core.bench import BenchSize, bench_inputs
ref, nf, nq = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
import fastforks.tracking.models.tapir.model as tm
if len(sys.argv) > 4:
    a, b = sys.argv[4].split(",")
    tm.Kernels.chunks = (int(a), None if b == "None" else int(b))
m = fastforks.load(ref, mode="kernels", device="cuda")
(v, q), _ = bench_inputs(m, BenchSize(480, 854))
video = v.repeat(nf // v.shape[0] + 1, 1, 1, 1)[:nf].contiguous()
g = torch.Generator().manual_seed(0)
qs = torch.stack([torch.randint(0, nf, (nq,), generator=g).float(), torch.rand(nq, generator=g) * 853, torch.rand(nq, generator=g) * 479], 1).to(q.device, q.dtype)
torch.cuda.synchronize(); resident = torch.cuda.memory_allocated()
with torch.inference_mode():
    m(video, qs); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(3):
        torch.cuda.synchronize(); t = time.perf_counter(); m(video, qs); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
print(json.dumps({"ref": ref, "frames": nf, "queries": nq, "chunks": sys.argv[4] if len(sys.argv) > 4 else "-", "ms": round(statistics.median(ts) * 1e3, 2), "peak_over_resident_mib": round((torch.cuda.max_memory_allocated() - resident) / 2**20, 1)}))
