"""swin2sr kernels prototype: MLP fc1 + exact GELU as one vit_gemm GEMM (gelu epilogue). usage: proto_gelu.py REF H W"""
import statistics
import sys
import time
import warnings

import torch

import fastforks
from fastforks._core.bench import synthetic_image
from fastforks._core.patch import override
from fastforks.kernels import vit_gemm

warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
m = fastforks.load(ref, mode="kernels", device="cuda")
net = m._runner.net
img = synthetic_image(h, w, torch.device("cuda"))
g = vit_gemm.load(torch.device("cuda"))


def mlp(mm, x):
    y = g.gemm(x if x.is_contiguous() else x.contiguous(), mm.fc1.weight, mm.fc1.bias, gelu=True)
    return mm.fc2(y)


def med(f, n=3, rounds=3, warm=2):
    for _ in range(warm):
        f()
    rs = []
    for _ in range(rounds):
        ts = []
        for _ in range(n):
            torch.cuda.synchronize()
            t = time.perf_counter()
            f()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        rs.append(statistics.median(ts))
    return statistics.median(rs) * 1e3


with torch.inference_mode():
    ref_out = m(img).image.clone()
    t0 = med(lambda: m(img))
    for mod in net.modules():
        if type(mod).__name__ == "Mlp":
            override(mod, mlp)
    new = m(img).image.clone()
    t1 = med(lambda: m(img))
    d = (ref_out - new).abs()
    print(f"{ref} {h}x{w}: {t0:.2f} -> gelu-gemm {t1:.2f} ms; max {d.max():.3e} mean {d.mean():.3e} p99 {d.flatten()[::7].quantile(0.99):.3e}")
