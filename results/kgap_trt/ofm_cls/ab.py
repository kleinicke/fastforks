"""A/B of the aligned class probabilities (`seginfer.class_probs`, LOG 221; FF_ALIGN=1 after, 0 before: the script
swaps in the unaligned softmax): whole call (labels) in kernels mode, one model per process. EXTRA = comma-separated
libraries added to the card's `kernel_libs_on` (mask_up). Protocol: first call, 3 warm-ups, peak reset, median of 3
rounds x median of 5, peak over resident. Outputs (bench input + 2 random pairs) are saved; the `after` run reports the
differing labels against the `before` file. usage: ab.py H W REF"""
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
raw = "/home/florian/.cache/ff_r5_tmp/ofm_cls"
os.makedirs(raw, exist_ok=True)
commit = subprocess.run(["git", "-C", root, "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True).stdout.strip()
_a = _g.allows
_g.allows = lambda m, c=None: c is not None or _a(m, c)
_o = _c.ModelCard.kernel_libs_on
extra_libs = tuple(x for x in os.environ.get("EXTRA", "").split(",") if x)
label = "after" if os.environ.get("FF_ALIGN") == "1" else "before"
if label == "before":
    from fastforks.segmentation.models.oneformer import model as _om
    from fastforks.shared import seginfer as _si

    _si.class_probs = _om.class_probs = lambda c, d: c.float().softmax(-1)[..., :-1].to(d)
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
tag = f"{ref}_{'+'.join(x for x in extra_libs if x) or 'card'}_{h}x{w}"
torch.save(outs, f"{raw}/{label}_{tag}.pt")
cmp = ""
if label != "before" and os.path.exists(f"{raw}/before_{tag}.pt"):
    b = torch.load(f"{raw}/before_{tag}.pt")
    cmp = " ".join(f"differing={(x != y).sum().item()}/{x.numel()}" for x, y in zip(outs, b))
row = {"ref": ref, "label": label, "extra": list(extra_libs), "src": os.environ.get("PYTHONPATH", "").split(":")[1],
       "input": f"{h}x{w}", "ms": round(statistics.median(meds) * 1e3, 3), "rounds": [round(x * 1e3, 3) for x in meds],
       "first_s": round(first, 3), "peak_over_resident_mib": round(peak / 2**20, 1),
       "resident_mib": round(resident / 2**20, 1), "vs_before": cmp, "commit": commit, "gpu": torch.cuda.get_device_name(),
       "date": time.strftime("%Y-%m-%d %H:%M"), "command": " ".join(sys.argv)}
print(json.dumps(row), flush=True)
with open(f"{root}/results/kgap_trt/ofm_cls/ab.jsonl", "a") as f:
    f.write(json.dumps(row) + "\n")
