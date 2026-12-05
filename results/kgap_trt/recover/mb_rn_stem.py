"""Microbench: ReCoVEr-RN stem (7 x 7 stride-2 conv 6 -> 64 + ReLU) of a 1080 x 1920 pair, us (median 7 x 20)."""

import torch
import torch.nn.functional as F

from fastforks._optimize.conv_ops import conv_fused
from fastforks.kernels import cudnn_hacc, fvm_conv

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


i1, i2 = (torch.rand(1, 3, 1080, 1920, device=dev) * 2 - 1 for _ in "ab")
w = (torch.randn(64, 6, 7, 7, device=dev) / 294**0.5).half().contiguous(memory_format=CL)
b = torch.randn(64, device=dev).half() * 0.1
w8 = torch.zeros(64, 8, 7, 7, device=dev, dtype=torch.half)
w8[:, :6] = w
w8 = w8.contiguous(memory_format=CL)


def pair6():
    out = torch.empty((1, 6, 1080, 1920), dtype=torch.half, device=dev, memory_format=CL)
    return torch.cat((i1, i2), 1, out=out)


def pair8():
    out = torch.zeros((1, 8, 1080, 1920), dtype=torch.half, device=dev).contiguous(memory_format=CL)
    torch.cat((i1, i2), 1, out=out[:, :6])
    return out


z2 = torch.zeros((), device=dev).expand(1, 2, 1080, 1920)


def pair8b():
    out = torch.empty((1, 8, 1080, 1920), dtype=torch.half, device=dev, memory_format=CL)
    return torch.cat((i1, i2, z2), 1, out=out)


x6, x8 = pair6(), pair8()
assert torch.equal(pair8b(), x8)
ref = F.relu(F.conv2d(x6.float(), w.float(), b.float(), 2, 3))
cur = lambda: torch.relu_(cudnn_hacc.conv_half_acc(x6, w, b, [3, 3], [2, 2], fuse_bias=True))  # noqa: E731
cdr = lambda: torch.cudnn_convolution_relu(x6, w, b, (2, 2), (3, 3), (1, 1), 1)  # noqa: E731
fv8 = lambda: conv_fused(x8, w8, b, None, (3, 3), (2, 2), 1)  # noqa: E731
for name, fn in (("hacc+relu", cur), ("cudnn_conv_relu", cdr), ("fvm 8ch", fv8)):
    err = (fn().float() - ref).abs().max().item()
    print(f"{name}: {t(fn):.0f} us maxerr {err:.4f}", flush=True)
print(f"pair6 {t(pair6):.0f} us, pair8 {t(pair8):.0f} us, pair8 cat {t(pair8b):.0f} us", flush=True)
