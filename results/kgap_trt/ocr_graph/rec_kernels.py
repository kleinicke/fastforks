"""GPU time per kernel name of the kernels recogniser on the 1080x1920 text_page line batches, top entries.
usage: rec_kernels.py REF..."""
import collections
import sys
import warnings

import torch
from torch.profiler import ProfilerActivity, profile

import fastforks
from fastforks.ocr import _runner as R
from fastforks.ocr._api import text_page

warnings.filterwarnings("ignore")
img = torch.from_numpy(text_page(1080, 1920)).permute(2, 0, 1).cuda()[None].contiguous()
for ref in sys.argv[1:]:
    r = fastforks.load(ref, mode="kernels", device="cuda")._runner
    with torch.inference_mode():
        bgr = r._levels(img)
        page = r._det_input(bgr)
        p = r.ctx.params
        quads = R.text_boxes(r._detect(page), tuple(bgr.shape[-2:]), box_threshold=p.box_threshold,
                             unclip_ratio=p.unclip_ratio, max_candidates=r.max_candidates, labels=r._labels)
        batches = [x for _, x in R.rec_batches(R.line_crops(bgr, quads, r._crop_quads), 6, r._rec_lines)]
        rec = r._page_recogniser(page)
        for _ in range(3):
            [rec(x) for x in batches]
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as pr:
            [rec(x) for x in batches]
            torch.cuda.synchronize()
    agg = collections.defaultdict(lambda: [0.0, 0])
    for e in pr.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            agg[e.name[:110]][0] += e.device_time / 1e3
            agg[e.name[:110]][1] += 1
    tot = sum(v[0] for v in agg.values())
    print(ref, [tuple(x.shape) for x in batches], "total", round(tot, 3), "launches", sum(v[1] for v in agg.values()))
    for k, (t, n) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:30]:
        print(f"  {t:7.3f} {n:4d} {k}")
    del r
    torch.cuda.empty_cache()
