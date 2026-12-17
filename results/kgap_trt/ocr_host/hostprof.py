"""cProfile of the kernels OCR call on a 1080x1920 text page (top functions by own time). usage: hostprof.py REF"""
import cProfile
import pstats
import sys
import warnings

import torch

import fastforks
from fastforks.ocr._api import text_page

warnings.filterwarnings("ignore")
img = torch.from_numpy(text_page(1080, 1920)).permute(2, 0, 1).cuda()[None].contiguous()
r = fastforks.load(sys.argv[1], mode="kernels", device="cuda")._runner
with torch.inference_mode():
    for _ in range(5):
        r(img)
    torch.cuda.synchronize()
    pr = cProfile.Profile()
    pr.enable()
    for _ in range(20):
        r(img)
    torch.cuda.synchronize()
    pr.disable()
pstats.Stats(pr).sort_stats("tottime").print_stats(35)
