"""Microbench: CodeFormer ResBlock / Upsample convs, the current `cnn_kernels.conv_ep` path vs fvm_conv fused epilogues.

Shapes of the 512 x 512 face. conv1 = conv + bias, conv2 = conv + bias + residual. Times in us, median of 7 x 20 calls.
"""

import torch
from torch import nn

from fastforks._optimize.conv_ops import conv_fused
from fastforks.kernels import fvm_conv
from fastforks.shared import cnn_kernels
from fastforks.shared.cnn_kernels import CL, conv_ep

dev = torch.device("cuda")
fvm_conv.load(dev)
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


for cin, cout, hw in [(64, 64, 512), (64, 128, 256), (128, 128, 256), (128, 128, 128), (128, 256, 64), (256, 256, 64),
                      (256, 256, 32), (512, 512, 16), (512, 256, 32), (256, 128, 128), (128, 64, 512)]:
    net = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.Conv2d(cout, cout, 3, padding=1)).to(dev).eval()
    cnn_kernels.prepare_generic(net, dev)
    c1, c2 = net[0], net[1]
    x = torch.randn(1, cin, hw, hw, device=dev).half().contiguous(memory_format=CL)
    y = torch.randn(1, cout, hw, hw, device=dev).half().contiguous(memory_format=CL)
    w1, w2 = c1.weight[:cout].contiguous(memory_format=CL), c2.weight[:cout].contiguous(memory_format=CL)
    b1, b2 = c1.bias[:cout], c2.bias[:cout]
    a1 = t(lambda: conv_ep(c1, x))
    a2 = t(lambda: conv_ep(c2, y, r=x if cin == cout else y))
    res = x if cin == cout else y
    f1 = t(lambda: conv_fused(x, w1, b1, None, (1, 1), (1, 1), 0))
    f2 = t(lambda: conv_fused(y, w2, b2, res, (1, 1), (1, 1), 0))
    d1 = (conv_ep(c1, x).float() - conv_fused(x, w1, b1, None, (1, 1), (1, 1), 0).float()).abs().max().item()
    d2 = (conv_ep(c2, y, r=res).float() - conv_fused(y, w2, b2, res, (1, 1), (1, 1), 0).float()).abs().max().item()
    print(f"{cin}->{cout} {hw}: conv1 cur {a1:.0f} fvm {f1:.0f} | conv2+res cur {a2:.0f} fvm {f2:.0f} us"
          f" | maxdiff {d1:.4f} {d2:.4f} | fuse {c1._fuse} {c2._fuse}", flush=True)
