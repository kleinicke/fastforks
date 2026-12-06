"""GPU time and launch count per stage of one kernels-mode call (graphs off, bench input): markers (`torch.cuda._sleep`)
before / after the backbone, encoder, each decoder layer and the decoder heads; kernels listed in launch order.
usage: split.py REF H W [TOPN] [SEGMENT: also list its kernels in launch order]"""
import collections
import sys
import warnings

import torch
from torch.profiler import ProfilerActivity, profile

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
topn = int(sys.argv[4]) if len(sys.argv) > 4 else 8
show = sys.argv[5] if len(sys.argv) > 5 else None
m = fastforks.load(ref, mode="kernels", device="cuda", cuda_graphs=False)
net = m._runner.net


def mark(name):
    def hook(*_):
        torch.cuda._sleep(1)
        names.append(name)
    return hook


names = []
parts = [("backbone", net.backbone), ("encoder", net.encoder)]
parts += [(f"dec{i}", l) for i, l in enumerate(net.decoder.layers)]
for n, mod in parts:
    mod.register_forward_pre_hook(mark(n))
    mod.register_forward_hook(mark("/" + n))
args, kw = bench_inputs(m, BenchSize(h, w, 8))
with torch.inference_mode():
    for _ in range(3):
        m(*args, **kw)
    torch.cuda.synchronize()
    names.clear()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        m(*args, **kw)
        torch.cuda.synchronize()
evs = sorted((e for e in p.events() if e.device_type.name == "CUDA"), key=lambda e: e.time_range.start)
seg, mi = "pre", 0
tot, cnt, top = collections.Counter(), collections.Counter(), collections.defaultdict(collections.Counter)
for e in evs:
    if "spin" in e.name.lower() or "sleep" in e.name.lower():
        n = names[mi]
        mi += 1
        seg = ("after_" + n[1:]) if n.startswith("/") else n
        continue
    if seg == show:
        print(f"{e.device_time_total:8.1f} us  {e.name[:110]}")
    tot[seg] += e.device_time_total
    cnt[seg] += 1
    top[seg][e.name[:90]] += e.device_time_total
print(f"{ref} {h}x{w}: total {sum(tot.values()) / 1e3:.3f} ms GPU, {sum(cnt.values())} kernels")
for s in tot:
    print(f"== {s}: {tot[s] / 1e3:.3f} ms, {cnt[s]} kernels")
    for k, v in top[s].most_common(topn):
        print(f"   {v / 1e3:7.3f}  {k}")
