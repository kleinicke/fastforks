"""Device-side pieces of the OCR call outside the networks (1080x1920 page, ppocrv6-tiny kernels). usage: micro.py"""
import statistics
import time
import warnings

import torch

import fastforks
from fastforks.detection._cv2_resize import cv2_linear
from fastforks.ocr import _runner as R
from fastforks.ocr._api import text_page

warnings.filterwarnings("ignore")
m = fastforks.load("ppocrv6-tiny@1", mode="kernels", device="cuda")
r = m._runner
img = torch.from_numpy(text_page(1080, 1920)).permute(2, 0, 1).cuda()[None].contiguous()


def med(f, n=25, warm=5):
    for _ in range(warm):
        f()
    ts = []
    for _ in range(n):
        torch.cuda.synchronize()
        t = time.perf_counter()
        f()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return round(statistics.median(ts) * 1e3, 3)


with torch.inference_mode():
    bgr = r._levels(img)
    size = R.det_size(*bgr.shape[-2:])
    page = R.det_input(bgr)
    pred = r._detect(page)
    t = {
        "levels": med(lambda: r._levels(img)),
        "cv2_linear": med(lambda: cv2_linear(bgr, *size)),
        "det_input": med(lambda: R.det_input(bgr)),
        "to_f16": med(lambda: page.to(torch.float16)),
        "pred_float_cpu": med(lambda: pred.float().cpu()),
        "pred_half_cpu": med(lambda: pred.cpu()),
    }
    host = torch.empty(pred.shape, dtype=torch.float32, pin_memory=True)
    t["pred_float_pinned"] = med(lambda: host.copy_(pred.float(), non_blocking=True))
    t["pred_float_pinned_alloc"] = med(lambda: torch.empty(pred.shape, dtype=torch.float32, pin_memory=True).copy_(pred.float(), non_blocking=True))
    t["components"] = med(lambda: R.components(pred > R.DET_THRESH, r._labels))
    print(t)
