"""ppocrv5-mobile detector stem (3 -> 12, 3x3 stride 2) at 1088x1920 fp16: variants' GPU time and max diff."""
import statistics
import time

import torch
import torch.nn.functional as F

from fastforks._optimize import conv_ops
from fastforks.kernels import fvm_conv

dev = torch.device("cuda")
fvm_conv.load(dev)
torch.manual_seed(0)
x = torch.randn(1, 3, 1088, 1920, device=dev).half()
w = (torch.randn(12, 3, 3, 3, device=dev) * 0.3).half()
b = torch.randn(12, device=dev).half()
bn = torch.nn.BatchNorm2d(12).to(dev).half().eval()


def med(f, n=21, warm=5):
    for _ in range(warm):
        f()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize()
        t = time.perf_counter()
        f()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1e3


cl = torch.channels_last
wcl = w.contiguous(memory_format=cl)
ref = F.conv2d(x, w, b, 2, 1)
variants = {
    "nchw conv + bn": lambda: bn(F.conv2d(x, w, None, 2, 1)),
    "nchw conv bias": lambda: F.conv2d(x, w, b, 2, 1),
    "to CL + conv bias": lambda: F.conv2d(x.contiguous(memory_format=cl), wcl, b, 2, 1),
    "nchw conv bias -> CL": lambda: F.conv2d(x, w, b, 2, 1).contiguous(memory_format=cl),
}
w8 = torch.zeros(16, 8, 3, 3, device=dev).half()
w8[:12, :3] = w
w8 = w8.contiguous(memory_format=cl)
b16 = torch.zeros(16, device=dev).half()
b16[:12] = b


def pad8():
    xp = torch.empty((1, 8, 1088, 1920), dtype=x.dtype, device=dev, memory_format=cl)
    xp[:, 3:].zero_()
    xp[:, :3].copy_(x)
    return conv_ops.conv_fused(xp, w8, b16, None, (1, 1), (1, 1 * 2), 0)


def pad8b():
    xp = torch.empty((1, 8, 1088, 1920), dtype=x.dtype, device=dev, memory_format=cl)
    xp[:, 3:].zero_()
    xp[:, :3].copy_(x)
    return conv_ops.conv_fused(xp, w8, b16, None, (1, 1), (2, 2), 0)


variants["pad8 + fvm (16 out)"] = pad8b
with torch.inference_mode():
    for k, f in variants.items():
        try:
            y = f()
            d = (y[:, :12].float() - ref.float()).abs().max().item() if k != "nchw conv + bn" else float("nan")
            print(f"{k:24s} {med(f):.3f} ms  maxdiff {d:.4f} cl={y.is_contiguous(memory_format=cl)}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(k, "ERR", e)
    try:
        y = conv_ops.conv_fused(x.contiguous(memory_format=cl), wcl, b, None, (1, 1), (2, 2), 0)
        print("fvm c=3 k=12", (y.float() - ref.float()).abs().max().item(), med(lambda: conv_ops.conv_fused(x.contiguous(memory_format=cl), wcl, b, None, (1, 1), (2, 2), 0)))
    except Exception as e:  # noqa: BLE001
        print("fvm c=3 ERR", e)
