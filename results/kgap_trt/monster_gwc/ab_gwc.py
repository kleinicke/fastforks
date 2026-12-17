"""A/B of the rt-monster selective correlation: `selective_px` (scalar fp16 reads) vs `selective_cl` (8-byte reads).

usage: ab_gwc.py REF H W   (kernels mode, bench inputs; prints one JSON row per variant: median ms of 7 x 5 calls,
peak allocated above the model / reserved MB, output hash, and the selective kernel's own time from a profile)
"""
import gc, hashlib, json, statistics, subprocess, sys, time
import torch, fastforks
from torch.profiler import profile, ProfilerActivity
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.kernels import monster_gwc

ref, H, W = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip() + "+wt"
orig_load = monster_gwc.load


class _PxOnly:
    def __init__(self, k): self.k = k
    def launch(self, name, *a, **kw): return self.k.launch(name.replace("selective_cl", "selective_px"), *a, **kw)


m = fastforks.load(ref, mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(H, W, 1))
for variant in ("px", "cl", "px", "cl"):
    monster_gwc.load = (lambda dev: _PxOnly(orig_load(dev))) if variant == "px" else orig_load
    with torch.inference_mode():
        for _ in range(3): o = m(*args, **kw)
        torch.cuda.synchronize(); ts = []
        for _ in range(7):
            s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True); s.record()
            for _ in range(5): o = m(*args, **kw)
            e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e) / 5)
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); b0 = torch.cuda.memory_allocated()
        o = m(*args, **kw); torch.cuda.synchronize()
        peak = [round((torch.cuda.max_memory_allocated() - b0) / 2**20), round(torch.cuda.max_memory_reserved() / 2**20)]
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            m(*args, **kw); torch.cuda.synchronize()
    sel = sum(e.device_time_total for e in p.events() if e.name.startswith("selective")) / 1e3
    t = o if torch.is_tensor(o) else o.disparity
    print("AB", json.dumps(dict(ref=ref, input=f"bench {H}x{W}", variant=variant, ms=round(statistics.median(ts), 3), selective_ms=round(sel, 3), peak_mb=peak, hash=hashlib.sha256(t.float().cpu().numpy().tobytes()).hexdigest()[:16], commit=commit, gpu=torch.cuda.get_device_name(), torch=torch.__version__, date=time.strftime("%Y-%m-%d"))), flush=True)
