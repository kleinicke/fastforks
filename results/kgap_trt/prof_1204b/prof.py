"""Kernel-time profile of one kernels-mode call (eager, after warm-up): wall median, GPU total, top kernels.

usage: prof.py REF H W [REF H W ...]
"""
import collections, statistics, sys, time, warnings
import torch, fastforks, fastforks._core.errors
from fastforks._core.bench import BenchSize, bench_inputs
warnings.filterwarnings("ignore")
a = sys.argv[1:]
for i in range(0, len(a), 3):
    ref, h, w = a[i], int(a[i + 1]), int(a[i + 2])
    try:
        try:
            m = fastforks.load(ref, mode="kernels", device="cuda", cuda_graphs=False)
        except fastforks._core.errors.UnknownOptionError:
            m = fastforks.load(ref, mode="kernels", device="cuda")
        args, kw = bench_inputs(m, BenchSize(h, w, 1))
        call = lambda: m(*args, **kw)
        with torch.inference_mode():
            for _ in range(3): call()
            torch.cuda.synchronize(); r = []
            for _ in range(7):
                t = time.perf_counter(); call(); torch.cuda.synchronize(); r.append((time.perf_counter() - t) * 1e3)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
                call(); torch.cuda.synchronize()
        k, n = collections.Counter(), collections.Counter()
        for e in p.events():
            if e.device_type == torch.autograd.DeviceType.CUDA:
                name = e.name[:110]
                k[name] += e.device_time_total / 1e3; n[name] += 1
        print(f"### {ref} {h}x{w}: wall median {statistics.median(r):.2f} ms, GPU {sum(k.values()):.2f} ms, "
              f"{sum(n.values())} kernels, peak {torch.cuda.max_memory_allocated() >> 20} MB", flush=True)
        for name, t in k.most_common(25):
            print(f"{t:8.2f} ms {n[name]:4d}x {name}")
        del m; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    except Exception as e:  # noqa: BLE001
        print(f"### {ref} {h}x{w}: FAILED {e!r}"[:400], flush=True)
