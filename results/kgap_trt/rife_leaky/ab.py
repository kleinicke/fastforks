"""A/B of the RIFE IFBlock conv + bias (+ residual) + LeakyReLU path on `hitnet_conv` (card patched to list `hitnet_conv`; graphs on both sides via the `allows`
patch): off then on in one process (ONFIRST=1: on first). Protocol: first call, 3 warm-ups, peak reset, median of 3
rounds x median of 5, peak over resident; outputs of the bench input and 3 more random inputs compared (max abs
difference relative to the output's max abs).
usage: ab.py H W REF..."""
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
h, w, refs = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
root = "/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean"
commit = subprocess.run(["git", "-C", root, "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True).stdout.strip()
_a = _g.allows
_g.allows = lambda m, c=None: c is not None or _a(m, c)
_o = _c.ModelCard.kernel_libs_on


def flat(o):
    if isinstance(o, torch.Tensor):
        return [o.cpu()]
    if isinstance(o, dict):
        return [t for v in o.values() for t in flat(v)]
    if isinstance(o, (list, tuple)):
        return [t for v in o for t in flat(v)]
    if hasattr(o, "__dict__"):
        return flat(vars(o))
    return []


RULE = bool(os.environ.get("RULE"))
HC = __import__("fastforks.kernels.hitnet_conv", fromlist=["HitnetConv"]).HitnetConv
_cfg = HC._cfg


def run(ref, on):
    if RULE:  # gate on both sides; off = the library's own tile rule for dilated convs (analytic iterator)
        _c.ModelCard.kernel_libs_on = lambda s, d: (*_o(s, d), "hitnet_conv")
        HC._cfg = _cfg if on else (lambda self, m, k: -1)
    else:
        _c.ModelCard.kernel_libs_on = (lambda s, d: (*_o(s, d), "hitnet_conv")) if on else _o
    m = fastforks.load(ref, mode="kernels", device="cuda")
    args, kw = bench_inputs(m, BenchSize(h, w, 8))
    g = torch.Generator(device="cuda").manual_seed(1)
    extra = [[torch.rand(a.shape, generator=g, device="cuda").to(a.dtype) if a.is_floating_point() else a for a in args] for _ in range(3)]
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
        outs = flat(m(*args, **kw))
        INS[:] = [(args, kw)] + [(e, kw) for e in extra]
        for e in extra:
            outs += flat(m(*e, **kw))
    row = {"ref": ref, "hitnet_conv": on, "ab": "dilated tile rule" if RULE else "gate", "input": f"{h}x{w}", "ms": round(statistics.median(meds) * 1e3, 3),
           "rounds": [round(v * 1e3, 3) for v in meds], "first_s": round(first, 3),
           "peak_over_resident_mib": round(peak / 2**20, 1), "resident_mib": round(resident / 2**20, 1), "commit": commit,
           "gpu": torch.cuda.get_device_name(), "date": time.strftime("%Y-%m-%d %H:%M"), "command": " ".join(sys.argv)}
    print(json.dumps(row), flush=True)
    with open(f"{root}/results/kgap_trt/rife_leaky/ab.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    del m
    torch.cuda.empty_cache()
    return outs


def ref32(ref, ins):
    m = fastforks.load(ref, mode="portable", device="cuda", dtype="float32")
    with torch.inference_mode():
        outs = [t for a, kw in ins for t in flat(m(*a, **kw))]
    del m
    torch.cuda.empty_cache()
    return outs


INS = []
for ref in refs:
    if os.environ.get("ONFIRST"):
        on, off = run(ref, True), run(ref, False)
    else:
        off, on = run(ref, False), run(ref, True)
    assert len(off) == len(on) and all(x.shape == y.shape for x, y in zip(off, on))
    rel = [((x.float() - y.float()).abs().max() / x.float().abs().max().clamp_min(1e-12)).item() for x, y in zip(off, on) if x.is_floating_point()]
    print(ref, "off-on mean abs diff", [(x.float() - y.float()).abs().mean().item() for x, y in zip(off, on)], flush=True)
    print(ref, "outputs bit-equal" if all(torch.equal(x, y) for x, y in zip(off, on)) else f"rel max diff {max(rel):.2e} (median {statistics.median(rel):.2e})", len(off), flush=True)
    if os.environ.get("REF32"):
        r = ref32(ref, INS)
        for name, o in (("off", off), ("on", on)):
            err = [((x.float() - y.float()).abs().max() / y.float().abs().max().clamp_min(1e-12)).item() for x, y in zip(o, r) if x.is_floating_point()]
            mae = [(x.float() - y.float()).abs().mean().item() for x, y in zip(o, r) if x.is_floating_point()]
            print(ref, name, f"vs fp32 portable: rel max err {max(err):.2e} (median {statistics.median(err):.2e}), mean abs err {mae}", flush=True)
