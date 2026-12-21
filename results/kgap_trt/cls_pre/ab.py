"""A/B of torch_resize in the classification preprocessing (kernels mode, graphs on, `allows` patched on both sides so
both run the whole-call graph): per ref, off then on in one process. Protocol: first call, 3 warm-ups, peak reset, median of 3 rounds x
median of 5, peak over resident; logits of the bench input and of 4 COCO images (own sizes, eager + graph) compared
bit for bit (logits). usage: ab.py H W REF..."""
import json
import os
import statistics
import subprocess
import sys
import time
import warnings

import numpy as np
import torch
from PIL import Image

import fastforks
from fastforks._core import cards as _c
from fastforks._core import linux_graph_defaults as _g
from fastforks._core.bench import synthetic_image

warnings.filterwarnings("ignore")
h, w, refs = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
root = "/home/florian/projects/experiments/017-fastforks-lib/wt-v031-clean"
commit = subprocess.run(["git", "-C", root, "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True).stdout.strip()
coco = "/home/florian/projects/data/coco/val2017"
imgs = [torch.from_numpy(np.asarray(Image.open(f"{coco}/{n}").convert("RGB"))).permute(2, 0, 1)[None].float().div(255).cuda()
        for n in sorted(os.listdir(coco))[:4]]
img = synthetic_image(h, w, torch.device("cuda"))
_a = _g.allows
_g.allows = lambda m, c=None: c is not None or _a(m, c)
_o = _c.ModelCard.kernel_libs_on


def run(ref, on):
    _c.ModelCard.kernel_libs_on = (lambda s, d: (*_o(s, d), "torch_resize")) if on else _o
    m = fastforks.load(ref, mode="kernels", device="cuda")
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated()
    with torch.inference_mode():
        t = time.perf_counter()
        a = m(img).logits
        torch.cuda.synchronize()
        first = time.perf_counter() - t
        for _ in range(3):
            m(img)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        meds = []
        for _ in range(3):
            ts = []
            for _ in range(5):
                torch.cuda.synchronize()
                t = time.perf_counter()
                m(img)
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t)
            meds.append(statistics.median(ts))
        peak = torch.cuda.max_memory_allocated() - resident
        outs = [a.clone()] + [m(im).logits.clone() for im in imgs for _ in range(3)]
    row = {"ref": ref, "torch_resize": on, "input": f"{h}x{w}", "ms": round(statistics.median(meds) * 1e3, 3),
           "rounds": [round(v * 1e3, 3) for v in meds], "first_s": round(first, 3),
           "peak_over_resident_mib": round(peak / 2**20, 1), "resident_mib": round(resident / 2**20, 1), "commit": commit,
           "gpu": torch.cuda.get_device_name(), "date": time.strftime("%Y-%m-%d %H:%M"), "command": " ".join(sys.argv)}
    print(json.dumps(row), flush=True)
    with open(f"{root}/results/kgap_trt/cls_pre/ab.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    del m
    torch.cuda.empty_cache()
    return outs


for ref in refs:
    off, on = run(ref, False), run(ref, True)
    same = all(torch.equal(x.view(torch.int32), y.view(torch.int32)) for x, y in zip(off, on, strict=True))
    print(ref, "outputs bit-equal" if same else "OUTPUTS DIFFER", len(off), flush=True)
