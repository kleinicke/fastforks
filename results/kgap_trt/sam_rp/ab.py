"""SAM image encoder attention on `flash_hacc.attention_rp` screen (eager, kernels mode, one process).

    python ab.py REF H W

Variants: base (shipped: windows on sam_ops + SDPA, global blocks augmented SDPA), g (global blocks on attention_rp),
gw (global + windowed blocks on attention_rp), with fp32 scores (`32`) or fp16 scores (`16`).
Protocol: first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5. Output diff vs base.
"""

import json
import statistics
import sys
import time
import warnings

import torch

sys.path.insert(0, "/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean/results/kgap_trt/layout_scan")
import fastforks
from fastforks._core import linux_graph_defaults as _g
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.kernels import flash_hacc
from fastforks.promptable_segmentation.models.sam import fused
from fastforks.shared import sam_attention as sa
from xtree import flat

warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
_g.allows = lambda m, c=None: False
orig = fused.attend_rows
ST = {"v": "base"}


def rp_rows(qkv, bias, nh, rel, grid, window):
    v = ST["v"]
    glob = window == grid
    if v == "base" or (not glob and not v.startswith("gw")):
        return orig(qkv, bias, nh, rel, grid, window)
    (gh, gw), (wh, ww) = grid, window
    c = qkv.shape[-1] // 3
    d = c // nh
    hp, wp = gh + -gh % wh, gw + -gw % ww
    x = qkv.view(1, gh, gw, 3 * c)
    if (hp, wp) != (gh, gw):
        x = torch.cat([x, bias.expand(1, gh, wp - gw, 3 * c)], 2)
        x = torch.cat([x, bias.expand(1, hp - gh, wp, 3 * c)], 1)
    x = x.view(hp // wh, wh, wp // ww, ww, 3 * c).transpose(1, 2).reshape(-1, wh * ww, 3 * c)
    b, n = x.shape[:2]
    rh, rw, _ = rel
    q, k, vv = (t.transpose(1, 2) for t in x.view(b, n, 3, nh, d).unbind(2))
    r_q = q.transpose(1, 2).reshape(b, wh, ww, nh, d)
    rel_h = torch.einsum("bhwnc,hkc->bnhwk", r_q, rh).reshape(b, nh, n, wh)
    rel_w = torch.einsum("bhwnc,wkc->bnhwk", r_q, rw).reshape(b, nh, n, ww)
    o = flash_hacc.attention_rp(q, k, vv, rel_h, rel_w, ww, fp16_scores=v.endswith("16"))
    o = o.transpose(1, 2).reshape(hp // wh, wp // ww, wh, ww, c)
    return o.transpose(1, 2).reshape(hp, wp, c)[:gh, :gw].reshape(gh * gw, c)


fused.attend_rows = rp_rows
m = fastforks.load(ref, mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(h, w))
base = None
with torch.inference_mode():
    for v in ("base", "g32", "g16", "gw32", "gw16", "base", "g32", "g16", "gw32", "gw16"):
        ST["v"] = v
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            o = {k: t.float().clone() for k, t in flat(m(*args, **kw)).items()}
        except Exception as e:  # noqa: BLE001
            print(json.dumps({"ref": ref, "var": v, "error": repr(e)[:300]}), flush=True)
            continue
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
        md = {k: float((o[k] - base[k]).abs().max()) for k in o if o[k].shape == base[k].shape and o[k].numel()}
        print(json.dumps({"ref": ref, "var": v, "ms": round(statistics.median(rs), 3), "first_ms": round(first, 1),
                          "peak_alloc_mb": torch.cuda.max_memory_allocated() >> 20,
                          "peak_reserved_mb": torch.cuda.max_memory_reserved() >> 20, "maxdiff": md}), flush=True)
