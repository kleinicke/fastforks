"""Pixel-decoder encoder FFN pieces at OneFormer 1080p tokens (M=15120, C=256, F=1024), fp16-accumulate cuBLAS:
fc1 + ReLU (addmm + relu vs torch._addmm_activation), fc2 + residual and output_proj + residual (linear + add vs
vit_gemm res epilogue). Median of 3 x median of 20 (CUDA events), max |d| vs fp32 reference. usage: mb0.py"""
import statistics
import subprocess
import time

import torch
import torch.nn.functional as F

from fastforks._core.half import fp16_accumulate
from fastforks.kernels import vit_gemm

torch.manual_seed(0)
dev = torch.device("cuda")
g = vit_gemm.load(dev)
M, C, Fd = 15120, 256, 1024
x = torch.randn(M, C, device=dev).half()
r = torch.randn(M, C, device=dev).half()
h = torch.relu(torch.randn(M, Fd, device=dev)).half()
w1, b1 = (torch.randn(Fd, C, device=dev) / 16).half(), (torch.randn(Fd, device=dev) / 4).half()
w2, b2 = (torch.randn(C, Fd, device=dev) / 32).half(), (torch.randn(C, device=dev) / 4).half()
wo, bo = (torch.randn(C, C, device=dev) / 16).half(), (torch.randn(C, device=dev) / 4).half()


def t(fn):
    for _ in range(5):
        fn()
    meds = []
    for _ in range(3):
        ts = []
        for _ in range(20):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
        meds.append(statistics.median(ts))
    return statistics.median(meds)


def d(y, ref):
    return (y.float() - ref).abs().max().item()


commit = subprocess.run(["git", "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True).stdout.strip()
print(f"## mb0 {commit} {torch.cuda.get_device_name()} {time.strftime('%F %T')}")
ref1 = torch.relu(x.float() @ w1.float().t() + b1.float())
ref2 = h.float() @ w2.float().t() + b2.float() + r.float()
refo = x.float() @ wo.float().t() + bo.float() + r.float()
with torch.inference_mode(), fp16_accumulate():
    cases = {
        "fc1 linear+relu": lambda: torch.relu(F.linear(x, w1, b1)),
        "fc1 _addmm_activation": lambda: torch._addmm_activation(b1, x, w1.t()),
        "fc1 linear+relu_": lambda: F.linear(x, w1, b1).relu_(),
        "fc1 linear only": lambda: F.linear(x, w1, b1),
        "fc2 linear+add": lambda: r + F.linear(h, w2, b2),
        "fc2 vit_gemm res": lambda: g.gemm(h, w2, b2, res=r),
        "fc2 linear only": lambda: F.linear(h, w2, b2),
        "oproj linear+add": lambda: r + F.linear(x, wo, bo),
        "oproj vit_gemm res": lambda: g.gemm(x, wo, bo, res=r),
        "oproj linear only": lambda: F.linear(x, wo, bo),
    }
    for k, fn in cases.items():
        ref = ref1 if k.startswith("fc1") else ref2 if k.startswith("fc2") else refo
        y = fn()
        dd = d(y, ref) if "only" not in k else float("nan")
        print(f"{k:24s} {t(fn):.4f} ms  max|d| {dd:.4f}")
