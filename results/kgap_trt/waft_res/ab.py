"""A/B of WAFT-Stereo's 48-channel 3x3 convs on halo_conv (LOG 203): whole call in kernels mode, one model per process.
EXTRA = comma-separated libraries added to the card's `kernel_libs_on`; with halo_conv in EXTRA the run is `after`, else
`before` (same source tree). Protocol: first call, 3 warm-ups, peak reset, median of 3 rounds x median of 5, peak over
resident. Every output tensor (bench input + 2 random pairs) is saved; `after` reports torch.equal against `before`.
LOG 204: NOPRE=1 with halo_conv is `halo` (the LOG 203 path: group_silu's IN + SiLU pass, then conv3); `after` then also
reports torch.equal against `halo`.
usage: ab.py H W REF"""
import dataclasses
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
from fastforks.shared import cnn_kernels

warnings.filterwarnings("ignore")
h, w, ref = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
root = "/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean"
raw = "/home/florian/.cache/ff_r5_tmp/waft_res"
os.makedirs(raw, exist_ok=True)
commit = subprocess.run(["git", "-C", root, "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True).stdout.strip()
_a = _g.allows
_g.allows = lambda m, c=None: c is not None or _a(m, c)
_o = _c.ModelCard.kernel_libs_on
extra_libs = tuple(x for x in os.environ.get("EXTRA", "").split(",") if x)
label = ("halo" if os.environ.get("NOPRE") == "1" else "after") if "halo_conv" in extra_libs else "before"
if label == "halo":  # LOG 203: the IN + SiLU map written out, then the conv
    from fastforks.stereo.models.waft_stereo.kernels import inference as _inf

    _inf._in_act_conv = lambda conv, x, eps, gsilu, *, inplace, r=None: cnn_kernels.conv_ep(
        conv, _inf._in_act(x, eps, _inf.ACT["silu"], inplace=inplace, gsilu=gsilu), r=r)
_c.ModelCard.kernel_libs_on = lambda s, d: (*_o(s, d), *extra_libs)
replaced = []
_t = cnn_kernels.use_halo
cnn_kernels.use_halo = lambda model, dev: replaced.append(_t(model, dev)) or replaced[-1]


def leaves(o):
    if isinstance(o, torch.Tensor):
        return [o]
    if dataclasses.is_dataclass(o):
        return [t for f in dataclasses.fields(o) for t in leaves(getattr(o, f.name))]
    if isinstance(o, (list, tuple)):
        return [t for x in o for t in leaves(x)]
    if isinstance(o, dict):
        return [t for x in o.values() for t in leaves(x)]
    return []


m = fastforks.load(ref, mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(h, w, 8))
g = torch.Generator(device="cuda").manual_seed(1)
rnd = [[torch.rand(a.shape, generator=g, device="cuda").to(a.dtype) if torch.is_tensor(a) and a.is_floating_point() else a
        for a in args] for _ in range(2)]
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
    res = [m(*args, **kw)] + [m(*e, **kw) for e in rnd]
    outs = [t.float().cpu() for r in res for t in leaves(r)]
tag = f"{ref}_{h}x{w}"
torch.save(outs, f"{raw}/{label}_{tag}.pt")
cmp = ""
for other in ("before", "halo"):
    if label not in {"before", other} and os.path.exists(f"{raw}/{other}_{tag}.pt"):
        b = torch.load(f"{raw}/{other}_{tag}.pt")
        cmp += f"{other}: equal={all(torch.equal(x, y) for x, y in zip(outs, b))} " + " ".join(
            f"max|d|={(x - y).abs().max().item():.3e} mean|d|={(x - y).abs().mean().item():.3e}" for x, y in zip(outs, b)
        ) + "; "
row = {"ref": ref, "label": label, "extra": list(extra_libs), "replaced": replaced, "input": f"{h}x{w}", "ms": round(statistics.median(meds) * 1e3, 3), "rounds": [round(x * 1e3, 3) for x in meds],
       "first_s": round(first, 3), "peak_over_resident_mib": round(peak / 2**20, 1),
       "resident_mib": round(resident / 2**20, 1), "vs_before": cmp, "commit": commit, "gpu": torch.cuda.get_device_name(),
       "date": time.strftime("%Y-%m-%d %H:%M"), "command": " ".join(sys.argv)}
print(json.dumps(row), flush=True)
with open(f"{root}/results/kgap_trt/waft_res/ab.jsonl", "a") as f:
    f.write(json.dumps(row) + "\n")
