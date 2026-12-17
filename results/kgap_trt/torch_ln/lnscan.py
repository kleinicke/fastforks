"""Where PyTorch's own LayerNorm kernels still run in kernels mode: per ref (bench input), the summed GPU time of one call,
the part in PyTorch layer_norm kernels and their launch count (graph replays included; 2 profiled calls after 4 warm-ups).
`PATCH=1` (env): with the torch_ln patch.
usage: lnscan.py OUT.jsonl REF:HxW [REF:HxW ...]"""
import collections
import json
import os
import subprocess
import sys
import time
import warnings

import torch
from torch.profiler import ProfilerActivity, profile

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs

if os.environ.get("PATCH"):  # every supported fp16 last-dim F.layer_norm through torch_ln (as family_probe.py)
    import torch.nn.functional as F

    from fastforks.kernels import torch_ln

    _orig = F.layer_norm

    def _patched(x, shape, weight=None, bias=None, eps=1e-5):
        if len(shape) == 1 and x.ndim and shape[0] == x.shape[-1] and torch_ln.supported(x, weight, bias):
            return torch_ln.layer_norm(x, weight, bias, eps)
        return _orig(x, shape, weight, bias, eps)

    F.layer_norm = _patched

warnings.filterwarnings("ignore")
out = sys.argv[1]
root = fastforks.__file__.rsplit("/src/", 1)[0]
commit = subprocess.run(["git", "-C", root, "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True).stdout.strip()
for spec in sys.argv[2:]:
    ref, size = spec.split(":")
    h, w = (int(v) for v in size.split("x"))
    try:
        m = fastforks.load(ref, mode="kernels", device="cuda")
        args, kw = bench_inputs(m, BenchSize(h, w, 8))
        with torch.inference_mode():
            for _ in range(4):
                m(*args, **kw)
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as p:
                for _ in range(2):
                    m(*args, **kw)
                torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"ref": ref, "error": repr(e)[:300]}), flush=True)
        continue
    tot, ln, cnt = 0.0, collections.Counter(), collections.Counter()
    for ev in p.events():
        if ev.device_type != torch.autograd.DeviceType.CUDA:
            continue
        t = ev.device_time_total / 2e3
        tot += t
        if any(k in ev.name.lower() for k in ("layer_norm", "layernorm", "torch_ln")):
            ln[ev.name[:90]] += t
            cnt[ev.name[:90]] += 0.5
    row = {"ref": ref, "input": size, "patch": bool(os.environ.get("PATCH")), "gpu_ms": round(tot, 2), "ln_ms": round(sum(ln.values()), 3),
           "ln_kernels": {k: [round(v, 3), int(cnt[k])] for k, v in ln.most_common(6)},
           "commit": commit, "date": time.strftime("%Y-%m-%d %H:%M"), "gpu": torch.cuda.get_device_name()}
    print(json.dumps(row), flush=True)
    with open(out, "a") as f:
        f.write(json.dumps(row) + "\n")
    del m
    torch.cuda.empty_cache()
