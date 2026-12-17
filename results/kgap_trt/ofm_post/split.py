"""oneformer kernels 1080x1920: whole call vs the network alone (median of 9 after 3 warm-ups), and the top GPU kernels
of the post-processing (everything after `self.net`). usage: split.py REF H W"""
import statistics
import sys
import warnings
from collections import defaultdict

import torch
from torch.profiler import ProfilerActivity, profile

import fastforks
from fastforks._core.bench import bench_inputs, BenchSize

warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
m = fastforks.load(ref, mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(h, w))
net = m._runner.net
cap = {}
orig = net.forward


def timed(fn, n=9):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)


def grab(x):
    cap["x"] = x.clone()
    out = orig(x)
    cap["out"] = out
    return out


with torch.inference_mode():
    net.forward = grab
    m(*args, **kw)
    net.forward = orig
    print("input", tuple(args[0].shape), "net input", tuple(cap["x"].shape), "masks", tuple(cap["out"][0].shape),
          cap["out"][0].dtype, "classes", tuple(cap["out"][1].shape))
    t_all = timed(lambda: m(*args, **kw))
    t_net = timed(lambda: net(cap["x"]))
    print(f"whole {t_all:.2f} ms, net {t_net:.2f} ms, rest {t_all - t_net:.2f} ms")
    net.forward = lambda x: cap["out"]
    t_post = timed(lambda: m(*args, **kw))
    print(f"post only (net replaced by its outputs) {t_post:.2f} ms")
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        m(*args, **kw)
        torch.cuda.synchronize()
    agg = defaultdict(lambda: [0.0, 0])
    for e in p.events():
        if e.device_type.name == "CUDA":
            agg[e.name][0] += e.device_time_total / 1e3
            agg[e.name][1] += 1
    for k, (t, n) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:15]:
        print(f"  {t:7.2f} ms {n:4d}x {k[:150]}")
