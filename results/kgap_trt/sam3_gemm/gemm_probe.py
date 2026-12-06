"""SAM 3 encoder GEMM shapes (M = 5184 tokens, C = 1024): dpt_fused vs vit_gemm vs cuBLAS fp16-acc, same epilogue.
Prints ms (median of 3 rounds x median of 20), TFLOP/s and whether the outputs equal dpt_fused's.  usage: gemm_probe.py"""
import json
import statistics
import time

import torch
import torch.nn.functional as F

from fastforks._core.half import fp16_accumulate
from fastforks.kernels import dpt_fused, vit_gemm

dev = torch.device("cuda")
fu, vg = dpt_fused.load(dev), vit_gemm.load(dev)
print("gelu act", fu.gelu, "full_rate", fu.full_rate, "sms", fu.sms, fu.tag, vg.tag)


def timeit(fn, rounds=3, reps=20):
    for _ in range(3):
        fn()
    meds = []
    for _ in range(rounds):
        ts = []
        for _ in range(reps):
            torch.cuda.synchronize()
            t = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        meds.append(statistics.median(ts))
    return statistics.median(meds) * 1e3


torch.manual_seed(0)
m = 5184
for name, k, n, kind in (("qkv", 1024, 3072, "plain"), ("o", 1024, 1024, "res"), ("fc1", 1024, 4096, "gelu"),
                         ("fc2", 4096, 1024, "res")):
    x = (torch.randn(m, k, device=dev) * 0.5).half()
    w = (torch.randn(n, k, device=dev) / k**0.5).half()
    b = (torch.randn(n, device=dev) * 0.1).half()
    r = torch.randn(m, n, device=dev).half()
    kw_f = {"res": r} if kind == "res" else {"act": fu.gelu} if kind == "gelu" else {}
    kw_v = {"res": r} if kind == "res" else {"gelu": True} if kind == "gelu" else {}

    def cub():
        with fp16_accumulate():
            y = F.linear(x, w, b)
        if kind == "res":
            y += r
        elif kind == "gelu":
            y = F.gelu(y)
        return y

    fns = {"dpt_fused": lambda: fu.gemm(x, w, b, **kw_f), "vit_gemm": lambda: vg.gemm(x, w, b, **kw_v), "cublas": cub}
    ref = fns["dpt_fused"]()
    row = {"gemm": name, "m": m, "n": n, "k": k}
    for key, fn in fns.items():
        ms = timeit(fn)
        y = fn()
        row[key] = {"ms": round(ms, 4), "tflops": round(2 * m * n * k / ms / 1e9, 1),
                    "equal": bool(torch.equal(y, ref)), "maxdiff": float((y.float() - ref.float()).abs().max())}
    print(json.dumps(row), flush=True)
