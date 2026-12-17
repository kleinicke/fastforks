"""Host times of the DB box steps (`fastforks.ocr._db.boxes_from_rows`) on a 1080x1920 text page. usage: dbparts.py REF"""
import statistics
import sys
import time
import warnings

import numpy as np
import torch

import fastforks
from fastforks.kernels import ocr_levels
from fastforks.ocr import _db
from fastforks.ocr import _runner as R
from fastforks.ocr._api import text_page

warnings.filterwarnings("ignore")
m = fastforks.load(sys.argv[1], mode="kernels", device="cuda")
r = m._runner
img = torch.from_numpy(text_page(1080, 1920)).permute(2, 0, 1).cuda()[None].contiguous()


def med(f, n=15, warm=3):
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
    bgr = r._levels(img)
    pred = r._detect(R.det_input(bgr).to(r.dtype)); pred = pred.reshape(pred.shape[-2:])
    p = r.ctx.params
    comps = R.components(pred > R.DET_THRESH, ocr_levels.min_labels)
    pn = pred.float().cpu().numpy()
    t = {"n_comps": len(comps)}
    t["components"] = med(lambda: R.components(pred > R.DET_THRESH, ocr_levels.min_labels))
    t["pred_cpu"] = med(lambda: pred.float().cpu().numpy())
    kw = dict(box_thresh=p.box_threshold, unclip_ratio=p.unclip_ratio, max_candidates=1000)
    t["boxes_from_rows"] = med(lambda: _db.boxes_from_rows(pn, comps, tuple(bgr.shape[-2:]), **kw))
    t["pred_cpu_f16"] = med(lambda: pred.cpu().numpy())
    pn16 = pred.cpu().numpy()
    t["boxes_from_rows_f16"] = med(lambda: _db.boxes_from_rows(pn16, comps, tuple(bgr.shape[-2:]), **kw))
    t["hulls"] = med(lambda: [_db._component_hull(c) for c in comps])
    hulls = [_db._component_hull(c) for c in comps]
    t["hull_sizes"] = [len(h) for h in hulls]
    t["min_area_rect1"] = med(lambda: _db.min_area_rect(hulls))
    box, ss = _db.mini_boxes(_db.min_area_rect(hulls))
    t["mini_boxes"] = med(lambda: _db.mini_boxes(_db.min_area_rect(hulls))) - t["min_area_rect1"]
    t["box_score"] = med(lambda: [_db.box_score(pn, b) for b in box])
    grown = []

    def unclip():
        grown.clear()
        for b in box:
            d = _db._contour_area(b) * p.unclip_ratio / _db._arc_length(b)
            grown.append(_db._union_hull(_db.offset_round([(int(x), int(y)) for x, y in b], d)))

    t["unclip"] = med(unclip)
    t["grown_sizes"] = [len(g) for g in grown]
    t["min_area_rect2"] = med(lambda: _db.min_area_rect(grown))
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in t.items()})

    def fills():
        for b in box:
            h, w = pn.shape
            xmin = max(0, min(int(np.floor(b[:, 0].min())), w - 1))
            xmax = max(0, min(int(np.ceil(b[:, 0].max())), w - 1))
            ymin = max(0, min(int(np.floor(b[:, 1].min())), h - 1))
            ymax = max(0, min(int(np.ceil(b[:, 1].max())), h - 1))
            mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), np.uint8)
            _db.fill_poly(mask, (b - np.array([xmin, ymin], np.float32)).astype(np.int32))

    print("fill_poly only", round(med(fills), 3), "box sizes", [tuple(int(v) for v in np.ptp(b, 0)) for b in box][:6])
