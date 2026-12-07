"""Layout census of one kernels-mode call (eager, after 4 warm-ups): total kernel time, the cuDNN / cuBLAS layout
transpose kernels (nchwToNhwc / nhwcToNchw ...) and aten::copy_ kernel time, as one JSON row per ref.

    python census.py REF H W
"""

import collections
import json
import re
import sys
import time
import warnings

import torch
from torch.profiler import ProfilerActivity, profile

import fastforks
from fastforks._core import linux_graph_defaults as _g
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")
LAYOUT = re.compile(r"nchwToNhwc|nhwcToNchw|nchw2nhwc|nhwc2nchw|NchwToNhwc|NhwcToNchw|convert_?[Tt]ensor|transform_?[Tt]ensor", re.I)
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
_g.allows = lambda m, c=None: False
row = {"ref": ref, "size": f"{h}x{w}", "date": time.strftime("%Y-%m-%d"), "gpu": torch.cuda.get_device_name(0)}
try:
    m = fastforks.load(ref, mode="kernels", device="cuda")
    args, kw = bench_inputs(m, BenchSize(h, w))
    with torch.inference_mode():
        for _ in range(4):
            m(*args, **kw)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
            m(*args, **kw)
            torch.cuda.synchronize()
    byk, cnt = collections.Counter(), collections.Counter()
    copy_ms = 0.0
    for e in p.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            byk[e.name[:100]] += e.device_time / 1e3
            cnt[e.name[:100]] += 1
        elif e.name == "aten::copy_":
            copy_ms += sum(k.duration for k in (getattr(e, "kernels", []) or [])) / 1e3
    tot = sum(byk.values())
    lay = {k: v for k, v in byk.items() if LAYOUT.search(k)}
    row |= {"total_ms": round(tot, 3), "kernels": sum(cnt.values()), "layout_ms": round(sum(lay.values()), 3),
            "layout_n": sum(cnt[k] for k in lay), "layout_frac": round(sum(lay.values()) / tot, 4) if tot else 0,
            "copy_ms": round(copy_ms, 3), "copy_frac": round(copy_ms / tot, 4) if tot else 0,
            "layout_top": sorted(((round(v, 3), cnt[k], k) for k, v in lay.items()), reverse=True)[:4]}
except Exception as exc:  # noqa: BLE001
    row["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
print("ROW " + json.dumps(row), flush=True)
