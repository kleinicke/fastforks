"""vitmatte windowed attention route screen (eager, kernels mode, one process): base (augmented SDPA, F.pad),
dp (augmented operands built with the stride-zero suffix, `direct_pack`), rp (`flash_hacc.attention_rp`, the
relative-position terms in the kernel, also for the 196-token windows).

    python ab.py REF H W

Protocol: first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5. maxdiff / mean diff vs base output.
"""

import json
import statistics
import sys
import time
import warnings

import torch

import fastforks
from fastforks._core import linux_graph_defaults as _g
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.matting.models.vitmatte import model as vm

warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
_g.allows = lambda m, c=None: False
orig, min_tok = vm._attend, vm._RP_MIN_TOKENS


def setv(v):
    vm._RP_MIN_TOKENS = 0 if v == "rp" else min_tok
    if v == "base":
        vm._attend = orig
    else:
        def f(qkv, heads, rel, hw, *, direct_pack=False, rp=False):
            return orig(qkv, heads, rel, hw, direct_pack=direct_pack or v == "dp", rp=rp or v == "rp")
        vm._attend = f


m = fastforks.load(ref, mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(h, w))


def out():
    r = m(*args, **kw)
    t = getattr(r, "alpha", r)
    return torch.as_tensor(t).float().clone()


base = None
with torch.inference_mode():
    for v in ("base", "dp", "rp", "base", "dp", "rp"):
        setv(v)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        o = out()
        torch.cuda.synchronize()
        first = (time.perf_counter() - t0) * 1e3
        for _ in range(3):
            m(*args, **kw)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        rs = []
        for _ in range(3):
            ts = []
            for _ in range(5):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                m(*args, **kw)
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1e3)
            rs.append(statistics.median(ts))
        if base is None:
            base = o
        d = (o - base).abs()
        print(json.dumps({"ref": ref, "var": v, "ms": round(statistics.median(rs), 3), "first_ms": round(first, 1),
                          "peak_alloc_mb": torch.cuda.max_memory_allocated() >> 20,
                          "peak_reserved_mb": torch.cuda.max_memory_reserved() >> 20,
                          "maxdiff": float(d.max()), "meandiff": float(d.mean()), "same": bool(torch.equal(o, base))}),
              flush=True)
