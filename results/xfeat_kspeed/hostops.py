"""Host issue cost (us per call) of XFeat's dense net and its pieces on a tiny input, where the GPU never limits.

    python results/xfeat_kspeed/hostops.py

Capped unit, GPU lock.
"""

import time

import torch
import torch.nn.functional as F

import fastforks.matching as task
from fastforks.kernels import keypoint_nms


def host_us(fn, n=300):
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    dt = time.perf_counter() - t
    torch.cuda.synchronize()
    return round(dt / n * 1e6, 1)


def net_of(mode):
    m = task.load("xfeat", mode=mode, device="cuda")
    net = m._runner.net.xfeat.net  # noqa: SLF001
    return getattr(net, "module", net)


with torch.inference_mode():
    x = torch.rand(1, 1, 64, 64, device="cuda")
    for mode in ("portable", "kernels"):
        net = net_of(mode)
        print(mode, "net", host_us(lambda net=net: net(x)))
    y = torch.rand(1, 64, 16, 16, device="cuda")
    conv = torch.nn.Conv2d(64, 64, 3, padding=1, bias=False).cuda()
    mean, inv = torch.zeros(64, device="cuda"), torch.ones(64, device="cuda")
    bn = torch.nn.BatchNorm2d(64, affine=False).cuda().eval()
    print("F.conv2d", host_us(lambda: F.conv2d(y, conv.weight, None, 1, 1)))
    print("conv module", host_us(lambda: conv(y)))
    print("unfold", host_us(lambda: F.unfold(y, 3, padding=1)))
    w2 = conv.weight.reshape(64, -1)
    cols = F.unfold(y, 3, padding=1)
    print("matmul", host_us(lambda: torch.matmul(w2, cols)))
    print("mm", host_us(lambda: torch.mm(w2, cols[0])))
    print("bn+relu_", host_us(lambda: torch.relu_(bn(y))))
    f = keypoint_nms.BnRelu(y.device)
    print("BnRelu kernel", host_us(lambda: f(y, mean, inv)))
    print("relu_", host_us(lambda: torch.relu_(y)))
