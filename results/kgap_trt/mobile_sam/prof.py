"""mobile-sam kernels 1024x1024: time split (embed / predict, graphs on/off) and the top CUDA kernels (graphs off).

usage: prof.py
"""
import collections, json, statistics, subprocess, sys, time, warnings
import torch, fastforks
from torch.profiler import profile, ProfilerActivity
from fastforks._core.bench import BenchSize, bench_inputs
warnings.filterwarnings("ignore")


def med(fn, n=7, k=5):
    r = []
    for _ in range(n):
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(k): fn()
        torch.cuda.synchronize(); r.append((time.perf_counter() - t) / k * 1e3)
    return statistics.median(r)


commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
for graphs in (True, False):
    m = fastforks.load("mobile-sam", mode="kernels", device="cuda", cuda_graphs=graphs)
    args, kw = bench_inputs(m, BenchSize(1024, 1024, 1))
    r = m.runner if hasattr(m, "runner") else None
    with torch.inference_mode():
        for _ in range(5): m(*args, **kw)
        full = med(lambda: m(*args, **kw))
        emb = med(lambda: m.get_image_embeddings(args[0]))
        print("TIMING", json.dumps({"graphs": graphs, "full_ms": round(full, 3), "embed_ms": round(emb, 3), "commit": commit, "date": time.strftime("%Y-%m-%d"),
                                    "gpu": torch.cuda.get_device_name()}), flush=True)
        if not graphs:
            with profile(activities=[ProfilerActivity.CUDA]) as p:
                m(*args, **kw); torch.cuda.synchronize()
            ev = collections.defaultdict(lambda: [0, 0.0])
            for e in p.events():
                if e.device_type == torch.autograd.DeviceType.CUDA:
                    s = ev[e.name[:110]]; s[0] += 1; s[1] += e.device_time_total / 1e3 if hasattr(e, "device_time_total") else e.cuda_time_total / 1e3
            tot = sum(v[1] for v in ev.values())
            print(f"### kernels total {tot:.3f} ms GPU, {sum(v[0] for v in ev.values())} launches")
            for k, (c, t) in sorted(ev.items(), key=lambda x: -x[1][1])[:45]:
                print(f"{t:8.3f} ms {c:4d}x {k}")
    del m; torch.cuda.empty_cache()
