"""ppocrv5 kernels detector at 1088x1920: GPU kernel time per (op, input shapes), to place the costly kernels.
usage: detprof.py REF [TOPN]"""
import sys
import warnings

import torch
from torch.profiler import ProfilerActivity, profile

import fastforks
from fastforks.ocr import _runner as R
from fastforks.ocr._api import text_page

warnings.filterwarnings("ignore")
m = fastforks.load(sys.argv[1], mode="kernels", device="cuda")
r = m._runner
img = torch.from_numpy(text_page(1080, 1920)).permute(2, 0, 1).cuda()[None].contiguous()
with torch.inference_mode():
    page = R.det_input(r._levels(img)).to(r.dtype)
    for _ in range(5):
        r.det(page)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
        r.det(page)
        torch.cuda.synchronize()
print(prof.key_averages(group_by_input_shape=True).table(sort_by="self_cuda_time_total", row_limit=int(sys.argv[2]) if len(sys.argv) > 2 else 40, max_name_column_width=40, max_shapes_column_width=90))
