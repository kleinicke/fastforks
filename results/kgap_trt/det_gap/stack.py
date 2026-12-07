"""Kernel census of one kernels-mode call (after warm-ups): CUDA time by kernel name, by parent aten op, and the
copy kernels by their op chain and shapes.
EXTRA = comma-separated libraries added to the card. usage: stack.py REF H W (det_gap copy of ofm_prof2/prof.py, graphs off)"""
import collections
import os
import sys
import warnings

import torch
from torch.profiler import ProfilerActivity, profile

import fastforks
from fastforks._core import cards as _c
from fastforks._core import linux_graph_defaults as _g
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
_a = _g.allows
_g.allows = lambda m, c=None: False  # eager: kernels attributed to ops
_o = _c.ModelCard.kernel_libs_on
extra = tuple(x for x in os.environ.get("EXTRA", "").split(",") if x)
_c.ModelCard.kernel_libs_on = lambda s, d: (*_o(s, d), *extra)
m = fastforks.load(ref, mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(h, w))
with torch.inference_mode():
    for _ in range(4):
        m(*args, **kw)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], with_stack=True, record_shapes=True) as p:
        m(*args, **kw)
        torch.cuda.synchronize()
byk, byop = collections.Counter(), collections.Counter()
cnt = collections.Counter()
for e in p.events():
    for k in getattr(e, "kernels", []) or []:
        byop[e.name] += k.duration / 1e3
for e in p.events():
    if e.device_type == torch.autograd.DeviceType.CUDA:
        n = e.name[:110]
        byk[n] += e.device_time / 1e3
        cnt[n] += 1
tot = sum(byk.values())
print(f"## {ref} {h}x{w} EXTRA={','.join(extra)} total kernel time {tot:.2f} ms, {sum(cnt.values())} kernels")
for n, t in byk.most_common(45):
    print(f"{t:7.3f} ms {cnt[n]:4d}x {n}")
print("## by launching op")
for n, t in byop.most_common(30):
    print(f"{t:7.3f} ms {n}")
print("## stacks of the copy / elementwise / upsample ops (kernel ms, calls, op, input shapes, frames)")
want = {"aten::copy_", "aten::clamp_min", "aten::upsample_bilinear2d", "aten::add", "aten::cat", "aten::native_group_norm",
        "aten::bmm", "aten::mul", "aten::native_layer_norm", "aten::gelu", "aten::sigmoid_", "aten::cudnn_convolution", "aten::_efficient_attention_forward", "aten::mm"}
st, sc = collections.Counter(), collections.Counter()
for e in p.events():
    ks = getattr(e, "kernels", []) or []
    if e.name in want and ks:
        fr = [f for f in (e.stack or []) if "fastforks" in f or "rfdetr" in f][:3]
        key = (e.name, str(e.input_shapes)[:90], " < ".join(x.split("/")[-1] for x in fr))
        st[key] += sum(k.duration for k in ks) / 1e3
        sc[key] += 1
for k, t in st.most_common(40):
    print(f"{t:7.3f} ms {sc[k]:3d}x {k[0]} {k[1]} | {k[2]}")
print("## copy kernels by op chain (kernel ms, calls, chain, input shapes)")
ct, cc = collections.Counter(), collections.Counter()
for e in p.events():
    ks = getattr(e, "kernels", []) or []
    if e.name == "aten::copy_" and ks:
        ch, q = [], e.cpu_parent
        while q is not None and len(ch) < 4:
            ch.append(q.name)
            q = q.cpu_parent
        key = (" < ".join(ch), str(e.input_shapes)[:100])
        ct[key] += sum(k.duration for k in ks) / 1e3
        cc[key] += 1
for k, t in ct.most_common(40):
    print(f"{t:7.3f} ms {cc[k]:3d}x {k[0]} | {k[1]}")
