"""cProfile of the ppocrv6 kernels detector / recogniser host side (1080x1920 text_page). usage: hostprof.py REF det|rec"""
import cProfile
import pstats
import sys
import warnings

import torch

import fastforks
from fastforks.ocr import _runner as R
from fastforks.ocr._api import text_page

warnings.filterwarnings("ignore")
img = torch.from_numpy(text_page(1080, 1920)).permute(2, 0, 1).cuda()[None].contiguous()
m = fastforks.load(sys.argv[1], mode="kernels", device="cuda")
r = m._runner
with torch.inference_mode():
    bgr = r._levels(img)
    page = r._det_input(bgr)
    pred = r._detect(page)
    p = r.ctx.params
    quads = R.text_boxes(pred, tuple(bgr.shape[-2:]), box_threshold=p.box_threshold, unclip_ratio=p.unclip_ratio,
                         max_candidates=r.max_candidates, labels=r._labels)
    batches = [x for _, x in R.rec_batches(R.line_crops(bgr, quads, r._crop_quads), 6, r._rec_lines)]
    rec = r._page_recogniser(page)
    f = (lambda: r._detect(page)) if sys.argv[2] == "det" else (lambda: [rec(x) for x in batches])
    for _ in range(5):
        f()
    torch.cuda.synchronize()
    pr = cProfile.Profile()
    pr.enable()
    for _ in range(20):
        f()
    torch.cuda.synchronize()
    pr.disable()
pstats.Stats(pr).sort_stats("tottime").print_stats(25)
