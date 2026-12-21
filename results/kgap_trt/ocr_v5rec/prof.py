"""OCR kernels runner: timings of det / rec batches / full call and the top GPU kernels of the rec batches.
usage: prof.py REF [MODE] [TOPN]   (1080x1920 text_page, the speed_check OCR input)"""
import statistics
import sys
import time
import warnings

import torch
from torch.profiler import ProfilerActivity, profile

import fastforks
from fastforks.ocr import _runner as R
from fastforks.ocr._api import text_page

warnings.filterwarnings("ignore")
ref = sys.argv[1]
mode = sys.argv[2] if len(sys.argv) > 2 else "kernels"
topn = int(sys.argv[3]) if len(sys.argv) > 3 else 25
m = fastforks.load(ref, mode=mode, device="cuda")
r = m._runner
img = torch.from_numpy(text_page(1080, 1920)).permute(2, 0, 1).cuda()[None].contiguous()


def med(f, n=9, warm=3):
    for _ in range(warm):
        f()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize()
        t = time.perf_counter()
        f()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1e3


with torch.inference_mode():
    bgr = r._levels(img)
    page = R.det_input(bgr)
    pred = r._detect(page)
    p = r.ctx.params
    quads = R.text_boxes(pred, tuple(bgr.shape[-2:]), box_threshold=p.box_threshold, unclip_ratio=p.unclip_ratio,
                         max_candidates=r.max_candidates, labels=r._labels)
    crops = R.line_crops(bgr, quads, r._crop_quads)
    batches = [x for _, x in R.rec_batches(crops, 6, r._rec_lines)]
    rec = r._page_recogniser(page)
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    full = med(lambda: m(img))
    peak = (torch.cuda.max_memory_allocated() - base) / 2**20
    det = med(lambda: r._detect(page))
    recms = med(lambda: [rec(x) for x in batches])
    print(f"{ref} {mode}: full {full:.2f} ms (peak over resident {peak:.0f} MiB), det {det:.2f} ms, rec {len(batches)} batches "
          f"{recms:.2f} ms {[tuple(b.shape) for b in batches]}, lines {len(crops)}", flush=True)
    for name, f in (("rec", lambda: [rec(x) for x in batches]), ("det", lambda: r._detect(page))):
        f()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            f()
            torch.cuda.synchronize()
        agg = {}
        for e in prof.events():
            if e.device_type != torch.autograd.DeviceType.CUDA:
                continue
            a = agg.setdefault(e.name[:110], [0.0, 0])
            a[0] += e.device_time / 1e3
            a[1] += 1
        tot = sum(a[0] for a in agg.values())
        print(f"== {name}: kernel sum {tot:.2f} ms, {sum(a[1] for a in agg.values())} launches")
        for k, (t, n) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:topn]:
            print(f"  {t:7.3f} {n:4d}x {k}")
