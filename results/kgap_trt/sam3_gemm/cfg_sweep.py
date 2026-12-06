"""SAM 3 encoder GEMM shapes (M = 5184): every fp16 dpt_fused tile config (0-4) forced, ms + equality to the rule's
config (cfg 0 on GeForce).  usage: cfg_sweep.py"""
import json
import statistics
import time

import torch

from fastforks.kernels import dpt_fused

dev = torch.device("cuda")
fu = dpt_fused.load(dev)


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
rule = fu.gemm_cfg
for m in (5184, 4096):
    for name, k, n, kind in (("qkv", 1024, 3072, "plain"), ("o", 1024, 1024, "res"), ("fc1", 1024, 4096, "gelu"),
                             ("fc2", 4096, 1024, "res")):
        x = (torch.randn(m, k, device=dev) * 0.5).half()
        w = (torch.randn(n, k, device=dev) / k**0.5).half()
        b = (torch.randn(n, device=dev) * 0.1).half()
        r = torch.randn(m, n, device=dev).half()
        kw = {"res": r} if kind == "res" else {"act": fu.gelu} if kind == "gelu" else {}
        fu.gemm_cfg = rule
        ref = fu.gemm(x, w, b, **kw)
        row = {"gemm": name, "m": m, "n": n, "k": k, "rule": rule(m, n, k, kw.get("act", 0))}
        for cfg in range(5):
            fu.gemm_cfg = lambda *a, cfg=cfg: cfg
            try:
                y = fu.gemm(x, w, b, **kw)
                ms = timeit(lambda: fu.gemm(x, w, b, **kw))
                row[cfg] = [round(ms, 4), round(2 * m * n * k / ms / 1e9, 1), bool(torch.equal(y, ref))]
            except ValueError as e:
                row[cfg] = str(e)[:60]
        print(json.dumps(row), flush=True)
