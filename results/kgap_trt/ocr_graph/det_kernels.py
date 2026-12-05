"""GPU time per kernel name of the kernels detector (1080x1920 text_page), top entries. usage: det_kernels.py REF..."""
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
            r._detect(page)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU], record_shapes=True) as p:
            r._detect(page)
            torch.cuda.synchronize()
    agg = collections.defaultdict(lambda: [0.0, 0])
    for e in p.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            agg[e.name[:90]][0] += e.device_time / 1e3
            agg[e.name[:90]][1] += 1
    tot = sum(v[0] for v in agg.values())
    print(ref, "total", round(tot, 3), "launches", sum(v[1] for v in agg.values()))
    for k, (t, n) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:16]:
        print(f"  {t:7.3f} {n:4d} {k}")
    print(p.key_averages(group_by_input_shape=True).table(sort_by="device_time_total", row_limit=80, max_name_column_width=30,
                                                          max_shapes_column_width=70))
    full = collections.defaultdict(lambda: [0.0, 0])
    for e in p.events():
        if e.device_type == torch.autograd.DeviceType.CUDA and "elementwise_kernel<128" in e.name:
            full[e.name[e.name.find("nocast<") : e.name.find("nocast<") + 160]][0] += e.device_time / 1e3
            full[e.name[e.name.find("nocast<") : e.name.find("nocast<") + 160]][1] += 1
    for k, (t, n) in full.items():
        print(f"  {t:7.3f} {n:4d} {k}")
