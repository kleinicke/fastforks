"""A/B of the OneFormer query-transformer memory kept fp16 (`qmem`) and the pixel-decoder fc1 + ReLU epilogue
(`relu`): whole call (labels) in kernels mode, one model per process. BEFORE = comma-separated changes reverted
(monkeypatched); EXTRA = comma-separated libraries added to the card's `kernel_libs_on`. Protocol: first call, 3
warm-ups, peak reset, median of 3 rounds x median of 5, peak over resident. Outputs (bench input + 2 random images) are
saved; runs report the differing labels against the run with BEFORE=qmem,relu of the same EXTRA (vs_before).
usage: ab.py H W REF"""
import json
import os
import statistics
import subprocess
import sys
import time
import warnings

import torch

import fastforks
from fastforks._core import cards as _c
from fastforks._core import linux_graph_defaults as _g
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")
h, w, ref = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
root = "/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean"
raw = "/home/florian/.cache/ff_r5_tmp/ofm_qmem"
os.makedirs(raw, exist_ok=True)
commit = subprocess.run(["git", "-C", root, "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True).stdout.strip()
_a = _g.allows
_g.allows = lambda m, c=None: c is not None or _a(m, c)
_o = _c.ModelCard.kernel_libs_on
extra_libs = tuple(x for x in os.environ.get("EXTRA", "").split(",") if x)
rev = sorted(x for x in os.environ.get("BEFORE", "").split(",") if x)
xl = "+".join(extra_libs) or "card"
label = "before_" + "+".join(rev) + "_" + xl if rev else "new_" + xl
from fastforks.shared import maskformer as _mf

if "qmem" in rev:
    _fi = _mf._float32_island
    _mf._float32_island = lambda mod, dtype, keep=(): _fi(mod, dtype)
if "relu" in rev:
    _pk = _mf._patch_kernels_only
    _mf._patch_kernels_only = lambda m: None if type(m).__name__.endswith("PixelDecoderEncoderLayer") else _pk(m)
_c.ModelCard.kernel_libs_on = lambda s, d: (*_o(s, d), *extra_libs)
m = fastforks.load(ref, mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(h, w))
g = torch.Generator(device="cuda").manual_seed(1)
rnd = [[torch.rand(a.shape, generator=g, device="cuda").to(a.dtype) if a.is_floating_point() else a for a in args] for _ in range(2)]
torch.cuda.synchronize()
resident = torch.cuda.memory_allocated()
with torch.inference_mode():
    t = time.perf_counter()
    m(*args, **kw)
    torch.cuda.synchronize()
    first = time.perf_counter() - t
    for _ in range(3):
        m(*args, **kw)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    meds = []
    for _ in range(3):
        ts = []
        for _ in range(5):
            torch.cuda.synchronize()
            t = time.perf_counter()
            m(*args, **kw)
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        meds.append(statistics.median(ts))
    peak = torch.cuda.max_memory_allocated() - resident
    outs = [m(*args, **kw).labels.cpu()] + [m(*e, **kw).labels.cpu() for e in rnd]
tag = f"{ref}_{h}x{w}"
torch.save(outs, f"{raw}/{label}_{tag}.pt")
cmp = ""
base = f"{raw}/before_qmem+relu_{xl}_{tag}.pt"
if rev != ["qmem", "relu"] and os.path.exists(base):
    b = torch.load(base)
    cmp = " ".join(f"differing={(x != y).sum().item()}/{x.numel()}" for x, y in zip(outs, b))
row = {"ref": ref, "label": label, "extra": list(extra_libs), "input": f"{h}x{w}", "ms": round(statistics.median(meds) * 1e3, 3), "rounds": [round(x * 1e3, 3) for x in meds],
       "first_s": round(first, 3), "peak_over_resident_mib": round(peak / 2**20, 1),
       "resident_mib": round(resident / 2**20, 1), "vs_before": cmp, "commit": commit, "gpu": torch.cuda.get_device_name(),
       "date": time.strftime("%Y-%m-%d %H:%M"), "command": " ".join(sys.argv)}
print(json.dumps(row), flush=True)
with open(f"{root}/results/kgap_trt/ofm_qmem/ab.jsonl", "a") as f:
    f.write(json.dumps(row) + "\n")
