"""Microbench: ReCoVEr-RN BasicBlock convs, cudnn_hacc conv + separate relu / add vs fvm_conv fused epilogues.

Shapes of a 1080 x 1920 pair (cnet input 540 x 960 after the stride-2 stem). Times in us, median of 7 x 20 calls.
"""

import torch
import torch.nn.functional as F

from fastforks._optimize.conv_ops import conv_fused
from fastforks.kernels import cudnn_hacc, fvm_conv, raft_flow

dev = torch.device("cuda")
fvm_conv.load(dev)
CL = torch.channels_last
torch.manual_seed(0)


def t(fn, n=20, r=7):
    for _ in range(3):
        fn()
    ts = []
    for _ in range(r):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(n):
            fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1000 / n)
    return sorted(ts)[r // 2]


def hacc(x, w, b, p, s):
    return cudnn_hacc.conv_half_acc(x, w, b, [p, p], [s, s], fuse_bias=True)


rows = []
for cin, cout, h, w_, k, s in [
    (64, 64, 540, 960, 3, 1),
    (64, 128, 540, 960, 3, 2),
    (128, 128, 270, 480, 3, 1),
    (64, 128, 540, 960, 1, 2),
    (128, 256, 270, 480, 3, 2),
    (256, 256, 135, 240, 3, 1),
    (128, 256, 270, 480, 1, 2),
    (256, 256, 135, 240, 1, 1),
]:
    x = torch.randn(1, cin, h, w_, device=dev).half().contiguous(memory_format=CL).relu_()
    wt = (torch.randn(cout, cin, k, k, device=dev) / (cin * k * k) ** 0.5).half().contiguous(memory_format=CL)
    b = torch.randn(cout, device=dev).half() * 0.1
    p = k // 2
    ref = F.relu(F.conv2d(x.float(), wt.float(), b.float(), s, p))
    y1 = torch.relu_(hacc(x, wt, b, p, s))
    y2 = conv_fused(x, wt, b, None, (p, p), (s, s), 1)
    e1 = (y1.float() - ref).abs().max().item()
    e2 = (y2.float() - ref).abs().max().item()
    ta = t(lambda: hacc(x, wt, b, p, s))
    tr = t(lambda: torch.relu_(hacc(x, wt, b, p, s)))
    tf = t(lambda: conv_fused(x, wt, b, None, (p, p), (s, s), 1))
    tf0 = t(lambda: conv_fused(x, wt, b, None, (p, p), (s, s), 0))
    rows.append((cin, cout, h, w_, k, s, ta, tr, tf0, tf, e1, e2))
    print(f"{cin}->{cout} {h}x{w_} k{k} s{s}: hacc {ta:.0f} +relu {tr:.0f} | fvm a0 {tf0:.0f} a1 {tf:.0f} us"
          f" | maxerr hacc {e1:.4f} fvm {e2:.4f}", flush=True)

# a whole stride-1 block at each width: current (hacc + relu, hacc + relu, add, relu) vs fused
for c, h, w_ in [(64, 540, 960), (128, 270, 480), (256, 135, 240)]:
    x = torch.randn(1, c, h, w_, device=dev).half().contiguous(memory_format=CL).relu_()
    w1, w2 = ((torch.randn(c, c, 3, 3, device=dev) / (9 * c) ** 0.5).half().contiguous(memory_format=CL) for _ in "ab")
    b1, b2 = (torch.randn(c, device=dev).half() * 0.1 for _ in "ab")

    def cur():
        y = torch.relu_(hacc(x, w1, b1, 1, 1))
        y = torch.relu_(hacc(y, w2, b2, 1, 1))
        return torch.relu_(x + y)

    def hep():
        y = cudnn_hacc.conv_half_acc(x, w1, b1, [1, 1], [1, 1], fuse_bias=True,
                                     epilogue=lambda y, bb: raft_flow.bias_res_relu_(y, bb, None))
        y = cudnn_hacc.conv_half_acc(y, w2, b2, [1, 1], [1, 1], fuse_bias=True,
                                     epilogue=lambda y, bb: raft_flow.bias_res_relu_(y, bb, None))
        return raft_flow.bias_res_relu_(y, None, x)

    def fus():
        y = conv_fused(x, w1, b1, None, (1, 1), (1, 1), 1)
        y = conv_fused(y, w2, b2, None, (1, 1), (1, 1), 1)
        return raft_flow.bias_res_relu_(y, None, x)

    print(f"block {c} {h}x{w_}: current {t(cur):.0f} hacc+epi {t(hep):.0f} fvm {t(fus):.0f} us"
          f" | maxdiff fvm-cur {(fus().float() - cur().float()).abs().max().item():.4f}", flush=True)
