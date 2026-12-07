"""Where the aten::copy_ kernel time comes from: per (parent op, input shapes, fastforks source frames), the copy
kernel time (eager kernels mode, one call after 4 warm-ups).

    python copy_ops.py REF H W
"""

import collections
import sys
import warnings

import torch
from torch.profiler import ProfilerActivity, profile

import fastforks
from fastforks._core import linux_graph_defaults as _g
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
_g.allows = lambda m, c=None: False
m = fastforks.load(ref, mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(h, w))
with torch.inference_mode():
    for _ in range(4):
        m(*args, **kw)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], with_stack=True, record_shapes=True) as p:
        m(*args, **kw)
        torch.cuda.synchronize()
evs = p.events()
tot_ms = sum(e.device_time for e in evs if e.device_type == torch.autograd.DeviceType.CUDA) / 1e3
cp, cnt = collections.Counter(), collections.Counter()
for e in evs:
    if e.name != "aten::copy_":
        continue
    ks = getattr(e, "kernels", []) or []
    if not ks:
        continue
    par, chain = e.cpu_parent, []
    while par is not None and len(chain) < 3:
        chain.append(par.name.replace("aten::", ""))
        par = par.cpu_parent
    fr = [f.split("/")[-1] for f in (e.stack or []) if "fastforks" in f][:3]
    key = ("<".join(chain), str(e.input_shapes)[:120], " < ".join(fr))
    cp[key] += sum(k.duration for k in ks) / 1e3
    cnt[key] += 1
print(f"## {ref} {h}x{w} total {tot_ms:.3f} ms, copy_ {sum(cp.values()):.3f} ms")
for k, t in cp.most_common(25):
    print(f"{t:7.3f} ms {cnt[k]:3d}x {k[0]} {k[1]} | {k[2]}")
