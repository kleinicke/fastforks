"""sam3 DETR encoder self-attention (head dim 32, 5184 tokens at 1024) on real q / k / v of the 6 layers (kernels mode,
bench input): PyTorch SDPA vs `flash32` (variants hh / fh / ff; the earlier r2 / r4 CTA rows and the hx fp16-softmax variant were dropped). GPU time per launch (20 launches
between events, median of 3 rounds after 3 warm-ups), max |diff| and mean |diff| to float32 SDPA (and SDPA fp16's own).
usage: probe.py OUT.jsonl"""
import json
import subprocess
import sys
import statistics
import time
import warnings

import torch
import torch.nn.functional as F

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.kernels import flash32

warnings.filterwarnings("ignore")
out = sys.argv[1]
root = fastforks.__file__.rsplit("/src/", 1)[0]
commit = subprocess.run(["git", "-C", root, "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True).stdout.strip()
m = fastforks.load("sam3", mode="kernels", device="cuda", cuda_graphs=False)
flash32.load(torch.device("cuda"))
caught = []
sdpa = F.scaled_dot_product_attention


def grab(q, k, v, *a, **kw):
    if q.shape[2] == k.shape[2] and q.shape[2] > 1000 and q.shape[-1] == 32 and len(caught) < 6:  # noqa: PLR2004
        caught.append((q.clone(), k.clone(), v.clone()))
    return sdpa(q, k, v, *a, **kw)


args, kw = bench_inputs(m, BenchSize(1024, 1024, 8))
F.scaled_dot_product_attention = grab
with torch.inference_mode():
    m(*args, **kw)
F.scaled_dot_product_attention = sdpa
print("caught", len(caught), tuple(caught[0][0].shape), caught[0][0].dtype, caught[0][0].stride(), flush=True)


def gpu_ms(fn, reps=20):
    for _ in range(3):
        fn()
    meds = []
    for _ in range(3):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(reps):
            fn()
        e.record()
        torch.cuda.synchronize()
        meds.append(s.elapsed_time(e) / reps)
    return round(statistics.median(meds), 4)


rows = []
with torch.inference_mode():
    for i, (q, k, v) in enumerate(caught):
        want = sdpa(q.float(), k.float(), v.float())
        qt, kt, vt = (t.transpose(1, 2) for t in (q, k, v))  # [B, N, H, 32] views
        scale = q.shape[-1] ** -0.5
        qk = (q.float() @ k.float().transpose(-1, -2)).abs().max().item()
        fns = {"sdpa": lambda: sdpa(q, k, v)}
        for var in ("hh", "fh", "ff"):
            fns[var] = lambda f=flash32.Flash32(var, probe=0): f(qt, kt, vt, scale).transpose(1, 2)
        for name, fn in fns.items():
            got = fn().float()
            d = (got - want).abs()
            row = {"layer": i, "max_qk": round(qk, 1), "impl": name, "ms": gpu_ms(fn), "max_diff": round(d.max().item(), 5),
                   "mean_diff": round(d.mean().item(), 7), "commit": commit, "gpu": torch.cuda.get_device_name(),
                   "date": time.strftime("%Y-%m-%d %H:%M")}
            rows.append(row)
            print(json.dumps(row), flush=True)
with open(out, "a") as f:
    for r in rows:
        f.write(json.dumps({**r, "command": f"bash results/kgap_trt/ocr_v5rec/env.sh f32p results/kgap_trt/flash32/probe.py {out}"}) + "\n")
