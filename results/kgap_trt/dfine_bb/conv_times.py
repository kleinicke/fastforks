"""Per-conv GPU time of the HGNetv2 backbone's ReLU convs (kernels mode, bench input): the current path (cuDNN fused
conv + bias + ReLU, or the dw kernel), fvm_conv's fused ReLU conv, and the Lab shift add after it.
usage: conv_times.py REF H W"""
import sys
import warnings

import torch

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks._optimize.conv_ops import conv_fused
from fastforks.detection._convs import _padding
from fastforks.detection.models.dfine.net import HgConv

warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
m = fastforks.load(ref, mode="kernels", device="cuda", cuda_graphs=False)
net = m._runner.net
calls = []
for name, mod in net.backbone.named_modules():
    if isinstance(mod, HgConv):
        mod.register_forward_pre_hook(lambda mod, a, name=name: calls.append((name, mod, a[0].clone())))
args, kw = bench_inputs(m, BenchSize(h, w, 8))
with torch.inference_mode():
    m(*args, **kw)
    torch.cuda.synchronize()


def t(fn, n=20):
    """GPU time per call: n calls captured in one CUDA graph, replayed (no launch overhead)."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n):
            fn()
    for _ in range(3):
        g.replay()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(10):
        g.replay()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / (10 * n) * 1e3


tot = [0.0, 0.0, 0.0]
with torch.inference_mode():
    for name, mod, x in calls:
        c = mod.conv
        cur = t(lambda: mod.cv.conv_relu(c, x))
        dense = c.groups == 1 and c.in_channels % 8 == 0 and c.out_channels % 8 == 0
        fvm = t(lambda: conv_fused(x, c.weight, c.bias, None, _padding(c), c.stride, 1)) if dense else float("nan")
        y = mod.cv.conv_relu(c, x)
        add = t(lambda: y.add_(1.0)) if mod.lab is not None else 0.0
        tot[0] += cur
        tot[1] += fvm if dense else cur
        tot[2] += add
        print(f"{name:42s} {tuple(x.shape)!s:22s} k{c.kernel_size[0]} s{c.stride[0]} g{c.groups:4d} cout {c.out_channels:5d}"
              f"  cur {cur:6.1f}  fvm {fvm:6.1f}  add {add:5.1f} us")
print(f"total cur {tot[0]:.1f}  best-of(fvm) {tot[1]:.1f}  adds {tot[2]:.1f} us")
