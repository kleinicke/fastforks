"""OCR kernels runner: top aten ops (self device time, grouped by input shapes) of det and of the rec batches.
usage: prof_ops.py REF [TOPN]   (1080x1920 text_page)"""
import sys
import warnings

import torch
from torch.profiler import ProfilerActivity, profile

import fastforks
from fastforks.ocr import _runner as R
from fastforks.ocr._api import text_page

warnings.filterwarnings("ignore")
ref = sys.argv[1]
topn = int(sys.argv[2]) if len(sys.argv) > 2 else 30
m = fastforks.load(ref, mode="kernels", device="cuda")
r = m._runner
img = torch.from_numpy(text_page(1080, 1920)).permute(2, 0, 1).cuda()[None].contiguous()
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
    for name, f in (("rec", lambda: [rec(x) for x in batches]), ("det", lambda: r._detect(page))):
        for _ in range(3):
            f()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
            f()
            torch.cuda.synchronize()
        ka = [e for e in prof.key_averages(group_by_input_shape=True) if e.self_device_time_total > 0]
        ka.sort(key=lambda e: -e.self_device_time_total)
        print(f"== {name}: self device sum {sum(e.self_device_time_total for e in ka) / 1e3:.2f} ms")
        for e in ka[:topn]:
            print(f"  {e.self_device_time_total / 1e3:7.3f} {e.count:4d}x {e.key[:40]:40s} {str(e.input_shapes)[:150]}")
