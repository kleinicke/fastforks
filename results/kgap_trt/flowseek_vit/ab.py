"""A/B of flowseek-t's Depth Anything V2 ViT-S in kernels mode (LOG 198): each variant patches the loaded model's ViT
(`net.dav2.pretrained`), whole-call timing. Variants: base (upstream attention under autocast), sdpa, fv_<attn>
(FastViT, flash attention `attn`, fp16-accumulate GEMMs), fv_<attn>_fused (+ dpt_fused epilogue GEMMs), card (the
model as loaded, with the library's own switch). Protocol: first call, 3 warm-ups, peak reset, median of 3 rounds x
median of 5, peak over resident. Outputs vs the first variant and (REF32=1) vs fp32 portable: mean |diff| px.
MODE=portable: the portable fp16 runner (base only). SRC (env.sh): the source tree, e.g. a worktree of the commit before.
usage: ab.py H W REF VARIANT..."""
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
from fastforks.shared.depth_anything_v2 import fold_layer_scale, sdpa_attention, use_fast_vit

warnings.filterwarnings("ignore")
h, w, ref, variants = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4:]
root = "/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean"
commit = subprocess.run(["git", "-C", root, "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True).stdout.strip()
_a = _g.allows
_g.allows = lambda m, c=None: c is not None or _a(m, c)
_o = _c.ModelCard.kernel_libs_on
MODE = os.environ.get("MODE", "kernels")
EXTRA = ("fvm_conv", "cutlass_conv")  # LOG 196 / 197 gates on in every variant


def patch(m, v):
    vit = m._runner.net.dav2.pretrained
    if v.startswith("sdpa"):
        sdpa_attention(vit)
        if v.endswith("_fold"):
            fold_layer_scale(vit)
    elif v.startswith("fv_"):
        from fastforks.flow.models.flowseek import model as fs

        if "fold" in v:
            fold_layer_scale(vit)
        use_fast_vit(vit, attn=v.split("_")[1], fused=fs._FUSED[0] if "_fused" in v else None)


def run(v, args, kw, extra):
    _c.ModelCard.kernel_libs_on = lambda s, d: (*_o(s, d), *EXTRA, *(("fastbb",) if v == "card" else ()))
    m = fastforks.load(ref, mode=MODE, device="cuda")
    patch(m, v)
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
        outs = [m(*args, **kw).flow.cpu()] + [m(*e, **kw).flow.cpu() for e in extra]
    row = {"ref": ref, "variant": v, "mode": MODE, "src": os.environ.get("PYTHONPATH", "").split(":")[1], "input": f"{h}x{w}", "ms": round(statistics.median(meds) * 1e3, 3),
           "rounds": [round(x * 1e3, 3) for x in meds], "first_s": round(first, 3),
           "peak_over_resident_mib": round(peak / 2**20, 1), "resident_mib": round(resident / 2**20, 1), "commit": commit,
           "gpu": torch.cuda.get_device_name(), "date": time.strftime("%Y-%m-%d %H:%M"), "command": " ".join(sys.argv)}
    print(json.dumps(row), flush=True)
    with open(f"{root}/results/kgap_trt/flowseek_vit/ab.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    del m
    torch.cuda.empty_cache()
    return outs


m0 = fastforks.load(ref, mode=MODE, device="cuda")
args, kw = bench_inputs(m0, BenchSize(h, w, 8))
del m0
torch.cuda.empty_cache()
g = torch.Generator(device="cuda").manual_seed(1)
extra = [[torch.rand(a.shape, generator=g, device="cuda").to(a.dtype) if a.is_floating_point() else a for a in args] for _ in range(1)]
res = {v: run(v, args, kw, extra) for v in variants}
r32 = None
if "--ref32" in sys.argv or os.environ.get("REF32"):
    m = fastforks.load(ref, mode="portable", device="cuda", dtype="float32")
    with torch.inference_mode():
        r32 = [m(*args, **kw).flow.cpu()] + [m(*e, **kw).flow.cpu() for e in extra]
first = variants[0]
for v, o in res.items():
    d0 = [(x - y).abs().mean().item() for x, y in zip(o, res[first])]
    msg = f"{v}: mean |diff| vs {first} {['%.2e' % d for d in d0]}"
    if r32 is not None:
        msg += f"; vs fp32 portable {['%.5f' % (x - y).abs().mean().item() for x, y in zip(o, r32)]}"
    print(msg, flush=True)
