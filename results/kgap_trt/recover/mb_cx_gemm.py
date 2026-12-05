"""Microbench: ReCoVEr-CX ConvNeXt MLP GEMMs of a 1080 x 1920 pair, dpt_fused tile configs vs cuBLAS (fp16 acc).

us, median of 7 x 10 calls; TFLOPS in brackets. fc1 = GEMM + bias + erf GELU, fc2 = GEMM + bias + residual.
"""

import torch
import torch.nn.functional as F

from fastforks._core.half import fp16_accumulate
from fastforks.kernels import dpt_fused

dev = torch.device("cuda")
f = dpt_fused.load(dev)
torch.manual_seed(0)


def t(fn, n=10, r=7):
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


orig = f.gemm_cfg
for m, k, n, act in [
    (129600, 96, 384, f.gelu), (129600, 384, 96, 0),
    (32400, 192, 768, f.gelu), (32400, 768, 192, 0),
    (32400, 384, 1536, f.gelu), (32400, 1536, 384, 0),
    (32400, 768, 3072, f.gelu), (32400, 3072, 768, 0),
]:
    x = torch.randn(m, k, device=dev).half()
    w = (torch.randn(n, k, device=dev) / k**0.5).half()
    b = torch.randn(n, device=dev).half() * 0.1
    res = torch.randn(m, n, device=dev).half() if act == 0 else None
    fl = 2 * m * n * k / 1e6
    out = []
    ref = None
    for cfg in (0, 1, 2, 3, 4, 5):
        f.gemm_cfg = lambda *_a, c=cfg: c
        try:
            y = f.gemm(x, w, b, act=act, res=res)
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001
            out.append(f"c{cfg} err")
            continue
        ref = y if ref is None else ref
        us = t(lambda: f.gemm(x, w, b, act=act, res=res))
        out.append(f"c{cfg} {us:.0f} [{fl / us:.0f}]")
    f.gemm_cfg = orig
    with fp16_accumulate():
        if act:
            cb = lambda: F.gelu(torch.addmm(b, x, w.t()))  # noqa: E731
        else:
            cb = lambda: torch.addmm(b, x, w.t()).add_(res)  # noqa: E731
        us = t(cb)
        mm = t(lambda: torch.mm(x, w.t()))
    print(f"M{m} K{k} N{n} {'gelu' if act else 'res'} rule c{orig(m, n, k, act)}: " + " ".join(out)
          + f" | cublas+epi {us:.0f} mm only {mm:.0f} [{fl / mm:.0f}]", flush=True)
