"""Per-part GPU times of the ppocrv5 kernels detector at 1088x1920 (backbone / neck / head, head pieces).
usage: parts.py REF"""
import statistics
import sys
import time
import warnings

import torch

import fastforks
from fastforks.ocr import _runner as R
from fastforks.ocr._api import text_page

warnings.filterwarnings("ignore")
m = fastforks.load(sys.argv[1], mode="kernels", device="cuda")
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
    page = R.det_input(r._levels(img)).to(r.dtype)
    det = r.det
    feats = det.backbone(page)
    neck = det.neck(feats)
    print(f"input {tuple(page.shape)}: det {med(lambda: det(page)):.2f} backbone {med(lambda: det.backbone(page)):.2f} "
          f"neck {med(lambda: det.neck(feats)):.2f} head {med(lambda: det.head(neck)):.2f} ms", flush=True)
