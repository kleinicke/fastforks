"""rtmw-x-384 kernels 1080p: GPU kernel time by kernel name, FUSED_PRECISE off vs on (torch.profiler, 3 calls each).
usage: prof.py"""
import collections, json, time, warnings
import torch, fastforks
from torch.profiler import ProfilerActivity, profile
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.pose.models.rtmpose import model as rm

warnings.filterwarnings("ignore")
for flag in (False, True):
    rm.FUSED_PRECISE = flag
    m = fastforks.load("rtmw-x-384", mode="kernels", device="cuda")
    args, kw = bench_inputs(m, BenchSize(1080, 1920, 1))
    with torch.inference_mode():
        for _ in range(5): m(*args, **kw)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            for _ in range(3): m(*args, **kw)
            torch.cuda.synchronize()
    agg = collections.defaultdict(lambda: [0.0, 0])
    for e in p.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            a = agg[e.name[:110]]; a[0] += e.device_time_total / 3e3; a[1] += 1
    tot = sum(v[0] for v in agg.values())
    print(f"### FUSED_PRECISE={flag} GPU {tot:.3f} ms/call, {sum(v[1] for v in agg.values()) // 3} launches")
    for k, (t, n) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:25]:
        print(f"  {t:8.3f} ms {n // 3:5d}x {k}")
    del m; torch.cuda.empty_cache()
print(json.dumps(dict(gpu=torch.cuda.get_device_name(), date=time.strftime("%Y-%m-%d"))))
