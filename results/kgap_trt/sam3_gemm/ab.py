"""SAM 3 whole call (bench input H x W) of the src on PYTHONPATH (`SRC=` in env.sh: a before worktree): first call,
3 warm-ups, peak over resident, median of 3 rounds x median of 5; outputs to NPZ, max |diff| to REF.npz if given.
`PIXEL_HACC=1|2` (env; exploratory rows on d82e5ecfd+dirty only, the final code always runs 2): sets `fast.PIXEL_HACC`
(pixel decoder convs with fp16 accumulation; 2: bias fused). `TORCH_LN=1` (env): the card as if it listed the
unpublished `torch_ln` library (trunk LayerNorms, and every other `nn.LayerNorm` by `_build`; LOG 176 rows: the older
`fast.TORCH_LN` switch, same kernels). `FLASH32=1` (env): likewise with the unpublished `flash32` (DETR encoder
self-attention).
usage: ab.py OUT.jsonl TAG MODE H W NPZ [REF.npz]"""
import dataclasses
import json
import os
import statistics
import subprocess
import sys
import time
import warnings

import numpy as np
import torch

import fastforks
from fastforks._core.bench import bench_inputs

warnings.filterwarnings("ignore")
out_path, tag, mode, h, w, npz = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
ref = dict(np.load(sys.argv[7])) if len(sys.argv) > 7 else None
root = fastforks.__file__.rsplit("/src/", 1)[0]
commit = subprocess.run(["git", "-C", root, "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True).stdout.strip()
dirty = bool(subprocess.run(["git", "-C", root, "status", "--porcelain", "src"], capture_output=True, text=True).stdout.strip())
variant = int(os.environ.get("PIXEL_HACC", "0"))
torch_ln = int(os.environ.get("TORCH_LN", "0"))
flash32 = int(os.environ.get("FLASH32", "0"))
extra = ("torch_ln",) * torch_ln + ("flash32",) * flash32
if extra:  # the card as if it listed these libraries (the gates of the trunk, the DETR encoder and `_build`)
    from fastforks._core.cards import ModelCard
    _libs = ModelCard.kernel_libs_on
    ModelCard.kernel_libs_on = lambda self, device: (*_libs(self, device), *extra)
t = time.perf_counter()
m = fastforks.load("sam3", mode=mode, device="cuda", **({"dtype": torch.float16} if mode == "portable" else {}))
torch.cuda.synchronize()
load_s = round(time.perf_counter() - t, 2)
if variant:
    from fastforks.promptable_segmentation.models.sam3 import fast
    fast.PIXEL_HACC = variant
    for conv in m._runner.net.mask_decoder.pixel_decoder.conv_layers:
        conv.weight.data = conv.weight.data.contiguous(memory_format=torch.channels_last)
resident = torch.cuda.memory_allocated()
raw = {}
select = m._runner.select_concepts


def capture(out, threshold, select=select):  # the 200 queries' raw outputs before the score threshold (saved call only)
    if raw.get("on"):
        raw.update({f"raw_{k}": v.float().cpu().numpy() for k, v in out.items()})
    return select(out, threshold)


m._runner.select_concepts = capture


def timeit(fn, rounds=3, reps=5):
    meds = []
    for _ in range(rounds):
        ts = []
        for _ in range(reps):
            torch.cuda.synchronize()
            t = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        meds.append(statistics.median(ts))
    return round(statistics.median(meds) * 1e3, 3)


def arrays(o):
    if isinstance(o, dict):
        items = o.items()
    else:
        items = ((f.name, getattr(o, f.name)) for f in dataclasses.fields(o))
    return {k: v.float().cpu().numpy() for k, v in items if isinstance(v, torch.Tensor)}


class S:
    height, width = h, w


args, kw = bench_inputs(m, S)
with torch.inference_mode():
    t = time.perf_counter()
    m(*args, **kw)
    torch.cuda.synchronize()
    first_s = round(time.perf_counter() - t, 3)
    for _ in range(3):
        m(*args, **kw)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    m(*args, **kw)
    torch.cuda.synchronize()
    peak = round((torch.cuda.max_memory_allocated() - resident) / 2**20, 1)
    ms = timeit(lambda: m(*args, **kw))
    raw["on"] = True
    saved = arrays(m(*args, **kw))
    del raw["on"]
    saved.update(raw)
np.savez(npz, **saved)
row = {"tag": tag, "mode": mode, "input": f"{h}x{w}", "pixel_hacc": variant, "torch_ln": torch_ln, "flash32": flash32, "ms": ms, "first_call_s": first_s,
       "load_s": load_s, "resident_mib": round(resident / 2**20, 1), "peak_over_resident_mib": peak,
       "shapes": {k: list(v.shape) for k, v in saved.items()}}
if "raw_pred_masks" in saved:
    row["raw_score_max"] = float(saved["raw_scores"].max())
if ref is not None:
    row["max_abs_diff_vs_ref"] = {k: float(f"{np.abs(v - ref[k]).max():.3g}") if v.shape == ref[k].shape else "shape"
                                  for k, v in saved.items() if v.size}
print(json.dumps(row), flush=True)
meta = {"commit": commit + ("+dirty" if dirty else ""), "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "command": f"[SRC=..] [PIXEL_HACC=..] [TORCH_LN=1] [FLASH32=1] bash results/kgap_trt/ocr_v5rec/env.sh s3ab results/kgap_trt/sam3_gemm/ab.py {' '.join(sys.argv[1:])}"}
with open(out_path, "a") as f:
    f.write(json.dumps({**meta, **row}) + "\n")
