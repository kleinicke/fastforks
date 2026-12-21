"""Census of the kernels path's conv_ep calls in one call (LOG 203): per (kernel, stride, in shape, out channels, act,
residual, path) the count and the CUDA time of the conv + epilogue (events around each call). usage: census.py REF H W"""
import sys
import warnings
from collections import defaultdict

import torch

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.shared import cnn_kernels as ck

warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
m = fastforks.load(ref, mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(h, w))
rec = defaultdict(list)
on = [False]
_ep = ck.conv_ep


def conv_ep(mod, x, s=None, t=None, act=0, *, r=None, keep_pad=False):
    if not on[0]:
        return _ep(mod, x, s, t, act, r=r, keep_pad=keep_pad)
    path = "fused" if ck._fusable(mod, x, act, r) else ("hacc" if getattr(mod, "_hacc", False) else "other")
    key = (tuple(getattr(mod, "kernel_size", ())), tuple(getattr(mod, "stride", ())), tuple(x.shape), mod.out_channels,
           act, r is not None, path, bool(getattr(mod, "_fuse", False)))
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    y = _ep(mod, x, s, t, act, r=r, keep_pad=keep_pad)
    b.record()
    rec[key].append((a, b))
    return y


ck.conv_ep = conv_ep
for name, mod in list(sys.modules.items()):  # modules that imported conv_ep by name
    if name.startswith("fastforks") and getattr(mod, "conv_ep", None) is _ep:
        mod.conv_ep = conv_ep
with torch.inference_mode():
    for _ in range(3):
        m(*args, **kw)
    torch.cuda.synchronize()
    on[0] = True
    m(*args, **kw)
    torch.cuda.synchronize()
rows = sorted(((sum(a.elapsed_time(b) for a, b in v), len(v), k) for k, v in rec.items()), reverse=True)
tot = sum(r[0] for r in rows)
print(f"{ref} {h}x{w}: conv_ep total {tot:.2f} ms in {sum(r[1] for r in rows)} calls")
print("ms n | kernel stride in_shape out act res path fuse_marked")
for t_, n, k in rows:
    print(f"{t_:7.3f} {n:4d} | {k}")
