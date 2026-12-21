"""Are dpt_fused erf-GELU GEMM outputs bit-equal between tile configs 0 and 2 (and 3)? Prints max abs diff."""

import torch

from fastforks.kernels import dpt_fused

dev = torch.device("cuda")
f = dpt_fused.load(dev)
torch.manual_seed(0)
orig = f.gemm_cfg
for m, k, n in [(1370, 1024, 4096), (32400, 768, 3072), (129600, 96, 384), (197, 768, 3072), (4096, 384, 1536)]:
    x = torch.randn(m, k, device=dev).half()
    w = (torch.randn(n, k, device=dev) / k**0.5).half()
    b = torch.randn(n, device=dev).half() * 0.1
    r = torch.randn(m, n, device=dev).half()
    out = {}
    for cfg in (0, 2, 3):
        f.gemm_cfg = lambda *_a, c=cfg: c
        out[cfg] = (f.gemm(x, w, b, act=f.gelu), f.gemm(x, w, b, res=r))
    f.gemm_cfg = orig
    for c in (2, 3):
        d = [(out[0][i].float() - out[c][i].float()).abs().max().item() for i in (0, 1)]
        print(f"M{m} K{k} N{n}: c0 vs c{c} gelu {d[0]:.3g} res {d[1]:.3g}", flush=True)
