"""Wall time per stage of the kernels OCR call (sync at each stage end) on a 1080x1920 text page. usage: stages.py REF..."""
import statistics
import sys
import time
import warnings

import numpy as np
import torch

import fastforks
from fastforks.ocr import _crop, _db
from fastforks.ocr import _runner as R
from fastforks.ocr._api import text_page

warnings.filterwarnings("ignore")
img = torch.from_numpy(text_page(1080, 1920)).permute(2, 0, 1).cuda()[None].contiguous()


def staged(r):
    p, t, s = r.ctx.params, {}, torch.cuda.synchronize

    def mark(k, t0=[0.0]):
        s()
        now = time.perf_counter()
        if k:
            t[k] = (now - t0[0]) * 1e3
        t0[0] = now

    mark(None)
    bgr = r._levels(img)
    page = R.det_input(bgr)
    rec = r._page_recogniser(page)
    mark("levels+det_input")
    pred = r._detect(page)
    mark("detect")
    comps = R.components(pred > R.DET_THRESH, r._labels)
    mark("components")
    pn = pred.float().cpu().numpy()
    mark("pred_cpu")
    quads, _ = _db.boxes_from_rows(pn, comps, tuple(bgr.shape[-2:]), box_thresh=p.box_threshold,
                                   unclip_ratio=p.unclip_ratio, max_candidates=r.max_candidates)
    quads = quads[_crop.sort_quads(quads)].astype(np.int32)
    mark("boxes")
    crops = R.line_crops(bgr, quads, r._crop_quads)
    mark("crops")
    batches = list(R.rec_batches(crops, 6, r._rec_lines))
    mark("rec_prep")
    best = [(ids, R.ctc_best(rec(x))) for ids, x in batches]
    mark("rec")
    for ids, (bp, bk) in best:
        R.ctc_decode_best(bp, bk, r.chars)
    mark("decode")
    return t


for ref in sys.argv[1:]:
    m = fastforks.load(ref, mode="kernels", device="cuda")
    r = m._runner
    with torch.inference_mode():
        for _ in range(3):
            staged(r)
        runs = [staged(r) for _ in range(15)]
        full = []
        for _ in range(15):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            m(img)
            torch.cuda.synchronize()
            full.append((time.perf_counter() - t0) * 1e3)
    out = {k: round(statistics.median(x[k] for x in runs), 3) for k in runs[0]}
    out["sum"] = round(sum(out.values()), 2)
    out["full_nosync"] = round(statistics.median(full), 2)
    print(ref, out, flush=True)
    del m, r
    torch.cuda.empty_cache()
