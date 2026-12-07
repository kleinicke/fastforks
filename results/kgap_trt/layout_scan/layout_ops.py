"""Which ops launch the cuDNN layout transposes: per launching op, input shapes and source frames, the layout-kernel
time and the op's total kernel time (eager kernels mode, one call after 4 warm-ups).

    python layout_ops.py REF H W
"""

import collections
import re
import sys
import warnings

import torch
from torch.profiler import ProfilerActivity, profile

import fastforks
from fastforks._core import linux_graph_defaults as _g
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")
LAYOUT = re.compile(r"nchwToNhwc|nhwcToNchw|convertTensor|NhwcToNchw|NchwToNhwc", re.I)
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
lay, tot, cnt = collections.Counter(), collections.Counter(), collections.Counter()
for e in p.events():
    ks = getattr(e, "kernels", []) or []
    if not ks or not any(LAYOUT.search(k.name) for k in ks):
        continue
    fr = [f.split("/")[-1] for f in (e.stack or []) if "fastforks" in f][:3]
    key = (e.name, str(e.input_shapes)[:140], " < ".join(fr))
    lay[key] += sum(k.duration for k in ks if LAYOUT.search(k.name)) / 1e3
    tot[key] += sum(k.duration for k in ks) / 1e3
    cnt[key] += 1
print(f"## {ref} {h}x{w} layout {sum(lay.values()):.3f} ms")
for k, t in lay.most_common(30):
    print(f"{t:7.3f} / {tot[k]:7.3f} ms {cnt[k]:3d}x {k[0]} {k[1]} | {k[2]}")
