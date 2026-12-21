"""GPU time per kernel name of the PP-OCRv6 kernels detector (eager `Program`) on the 1080x1920 text_page.
usage: det_kernels.py REF..."""
import collections
import sys
import warnings

import torch
from torch.profiler import ProfilerActivity, profile

import fastforks
from fastforks.ocr._api import text_page

warnings.filterwarnings("ignore")
img = torch.from_numpy(text_page(1080, 1920)).permute(2, 0, 1).cuda()[None].contiguous()
for ref in sys.argv[1:]:
    r = fastforks.load(ref, mode="kernels", device="cuda")._runner
    with torch.inference_mode():
        page = r._det_input(r._levels(img))
        for _ in range(3):
            r.det(page)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as pr:
            r.det(page)
            torch.cuda.synchronize()
    agg = collections.defaultdict(lambda: [0.0, 0])
    for e in pr.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            agg[e.name[:110]][0] += e.device_time / 1e3
            agg[e.name[:110]][1] += 1
    tot = sum(v[0] for v in agg.values())
    print(ref, tuple(page.shape), "total", round(tot, 3), "launches", sum(v[1] for v in agg.values()))
    for k, (t, n) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:30]:
        print(f"  {t:7.3f} {n:4d} {k}")
