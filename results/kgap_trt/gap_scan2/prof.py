"""Kernels-mode GPU kernel time by kernel name at 1080p (torch.profiler, 5 calls). usage: prof.py REF ..."""
import collections, json, sys, time, warnings
import torch, fastforks
from torch.profiler import ProfilerActivity, profile
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")
for ref in sys.argv[1:]:
    m = fastforks.load(ref, mode="kernels", device="cuda")
    args, kw = bench_inputs(m, BenchSize(int(__import__("os").environ.get("H", 1080)), int(__import__("os").environ.get("W", 1920)), 1))
    with torch.inference_mode():
        for _ in range(8): m(*args, **kw)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(20): m(*args, **kw)
        torch.cuda.synchronize()
        wall = (time.perf_counter() - t) / 20 * 1e3
        with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as p:
            for _ in range(5): m(*args, **kw)
            torch.cuda.synchronize()
    agg = collections.defaultdict(lambda: [0.0, 0])
    for e in p.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            a = agg[e.name[:120]]; a[0] += e.device_time_total / 5e3; a[1] += 1
    tot = sum(v[0] for v in agg.values())
    print(f"### {ref} wall {wall:.3f} ms, GPU {tot:.3f} ms/call, {sum(v[1] for v in agg.values()) // 5} launches")
    for k, (t, n) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:30]:
        print(f"  {t:8.3f} ms {n // 5:5d}x {k}")
    del m; torch.cuda.empty_cache()
print(json.dumps(dict(gpu=torch.cuda.get_device_name(), date=time.strftime("%Y-%m-%d"))))
