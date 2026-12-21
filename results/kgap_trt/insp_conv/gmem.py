"""Graph-mode memory of nhwc.py variants: allocated after warm-up, peak of one call, captured graphs.
usage: gmem.py REF VARIANT..."""
import os, sys, warnings
import torch, fastforks
from fastforks._core.bench import BenchSize, bench_inputs
sys.path.insert(0, os.path.dirname(__file__))
import nhwc
warnings.filterwarnings("ignore")
ref = sys.argv[1]
for v in map(int, sys.argv[2:]):
    torch.cuda.reset_peak_memory_stats()
    a_start = torch.cuda.memory_allocated()
    m = fastforks.load(ref, mode="kernels", device="cuda")
    nhwc.install(m._runner, v)
    args, kw = bench_inputs(m, BenchSize(1080, 1920, 1))
    a_load = torch.cuda.memory_allocated()
    with torch.inference_mode():
        peaks = []
        for _ in range(5):
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            m(*args, **kw)
            torch.cuda.synchronize()
            peaks.append(torch.cuda.max_memory_allocated() / 2**20)
        a_warm = torch.cuda.memory_allocated()
    cache = m._runner.graphs.cache
    print(f"{ref} v{v}: start {a_start/2**20:.0f} loaded {a_load/2**20:.0f} after-warm {a_warm/2**20:.0f} MiB, "
          f"call peaks {[round(p) for p in peaks]}, reserved {torch.cuda.memory_reserved()/2**20:.0f}, cache {cache!r:.200}",
          flush=True)
    del m, args, kw; torch.cuda.empty_cache()
