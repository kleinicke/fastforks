"""A/B of the OCR kernels runner at 1080x1920 (speed_check text_page): first call, full call median of 3 rounds x
median of 5 after 3 warm-ups, peak over resident, det / rec medians, texts. usage: ab.py REF [MODE] [DTYPE]"""
import hashlib
import importlib.util
import json
import os
import statistics
import sys
import time
import warnings

import torch

import fastforks
from fastforks.ocr import _runner as R
from fastforks.ocr._api import text_page

warnings.filterwarnings("ignore")
# the "before" runner: saved copies of modules in place of the package's (OLD_MODS="module=path,..." in import order)
olds = [f"fastforks.ocr.models.ppocrv5.model={os.environ['OLD_MODEL']}"] if os.environ.get("OLD_MODEL") else []
for item in olds + [i for i in os.environ.get("OLD_MODS", "").split(",") if i]:
    name, path = item.split("=")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
ref = sys.argv[1]
mode = sys.argv[2] if len(sys.argv) > 2 else "kernels"
dtype = sys.argv[3] if len(sys.argv) > 3 else None
img = torch.from_numpy(text_page(1080, 1920)).permute(2, 0, 1).cuda()[None].contiguous()
torch.cuda.synchronize()
t = time.perf_counter()
m = fastforks.load(ref, mode=mode, device="cuda", dtype=dtype)
torch.cuda.synchronize()
load_s = time.perf_counter() - t
t = time.perf_counter()
out = m(img)[0]
torch.cuda.synchronize()
first_s = time.perf_counter() - t


def med(f, rounds=3, n=5, warm=3):
    for _ in range(warm):
        f()
    meds = []
    for _ in range(rounds):
        ts = []
        for _ in range(n):
            torch.cuda.synchronize()
            t = time.perf_counter()
            f()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        meds.append(statistics.median(ts))
    return statistics.median(meds) * 1e3


r = m._runner
with torch.inference_mode():
    for _ in range(3):
        m(img)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    full = med(lambda: m(img))
    peak = (torch.cuda.max_memory_allocated() - base) / 2**20
    bgr = r._levels(img)
    page = R.det_input(bgr)
    pred = r._detect(page)
    p = r.ctx.params
    quads = R.text_boxes(pred, tuple(bgr.shape[-2:]), box_threshold=p.box_threshold, unclip_ratio=p.unclip_ratio,
                         max_candidates=r.max_candidates, labels=r._labels)
    batches = [x for _, x in R.rec_batches(R.line_crops(bgr, quads, r._crop_quads), 6, r._rec_lines)]
    rec = r._page_recogniser(page)
    det = med(lambda: r._detect(page))
    recms = med(lambda: [rec(x) for x in batches])
print(json.dumps({"ref": ref, "mode": mode, "dtype": str(r.dtype), "load_s": round(load_s, 3), "first_call_s": round(first_s, 3),
                  "full_ms": round(full, 2), "peak_over_resident_mib": round(peak), "resident_mib": round(base / 2**20),
                  "det_ms": round(det, 2), "rec_ms": round(recms, 2), "lines": len(out.texts),
                  "texts_md5": hashlib.md5("\n".join(out.texts).encode()).hexdigest()[:10], "texts": out.texts}, ensure_ascii=False))
