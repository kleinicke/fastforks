"""dw_conv (unrolled taps) vs fvm_conv dwconv on the depthwise convs of a D-FINE backbone (kernels mode, bench input):
bit-equality (plain, ReLU, SiLU; with the Lab shift vs dwconv + add_) and GPU time per call of every vec / tw variant, and of
ocr_levels.depthwise_nhwc where it takes the conv.
usage: dw_probe.py REF H W"""
import sys
import warnings

import torch

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks._optimize.conv_ops import dwconv as fvm_dw
from fastforks.detection._convs import _padding
from fastforks.detection._rtdetr import ConvBn
from fastforks.kernels import dw_conv, ocr_levels

warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
m = fastforks.load(ref, mode="kernels", device="cuda", cuda_graphs=False)
net = m._runner.net
calls = []
for name, mod in net.backbone.named_modules():
    if isinstance(mod, ConvBn) and mod.conv.groups > 1:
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


seen = set()
tot_old = tot_new = tot_auto = tot_ocr = 0.0
bad = 0
with torch.inference_mode():
    for name, mod, x in calls:
        c = mod.conv
        key = (tuple(x.shape), c.kernel_size, c.stride)
        wr = c.weight.detach()[:, 0].permute(1, 2, 0).contiguous()
        st, pd = c.stride, _padding(c)
        shift = getattr(getattr(mod, "lab", None), "shift", None)
        for act in (0, 1, 3):
            ref_y = fvm_dw(x, wr, c.bias, st, pd, act)
            for v in (2, 4, 8):
                for tw in (1, 2):
                    y = dw_conv.dwconv(x, wr, c.bias, st, pd, act, vec=v, tw=tw)
                    if not torch.equal(y.view(torch.int16), ref_y.view(torch.int16)):
                        bad += 1
                        print("MISMATCH", name, act, v, tw, (y.float() - ref_y.float()).abs().max().item())
            if shift is not None:
                r2 = fvm_dw(x, wr, c.bias, st, pd, act).add_(shift)
                y2 = dw_conv.dwconv(x, wr, c.bias, st, pd, act, shift=shift)
                if not torch.equal(y2.view(torch.int16), r2.view(torch.int16)):
                    bad += 1
                    print("MISMATCH shift", name, act)
        cnt = sum(1 for k in [key] if k in seen)
        seen.add(key)
        act = 1 if getattr(mod, "act", None) == "relu" else 0
        old = t(lambda: fvm_dw(x, wr, c.bias, st, pd, act))
        times = {(v, tw): t(lambda v=v, tw=tw: dw_conv.dwconv(x, wr, c.bias, st, pd, act, vec=v, tw=tw))
                 for v in (2, 4, 8) for tw in (1, 2)}
        auto = t(lambda: dw_conv.dwconv(x, wr, c.bias, st, pd, act))
        ocr_ok = ocr_levels.depthwise_nhwc(x, wr, c.bias, pd, act, stride=st) is not None
        ocr = t(lambda: ocr_levels.depthwise_nhwc(x, wr, c.bias, pd, act, stride=st)) if ocr_ok else float("nan")
        tot_ocr += ocr if ocr_ok else old
        best = min(times, key=times.get)
        tot_old += old
        tot_new += times[best]
        tot_auto += auto
        row = " ".join(f"v{v}t{tw}:{s:5.1f}" for (v, tw), s in times.items())
        print(f"{name:34s} {tuple(x.shape)!s:20s} k{c.kernel_size[0]} s{c.stride[0]} lab={shift is not None:d} "
              f"fvm {old:5.1f} ocr {ocr:5.1f} auto {auto:5.1f} best v{best[0]}t{best[1]} {times[best]:5.1f} | {row}")
print(f"mismatches {bad}; total fvm {tot_old:.1f} best {tot_new:.1f} auto {tot_auto:.1f} ocr_levels(else fvm) {tot_ocr:.1f} us")
