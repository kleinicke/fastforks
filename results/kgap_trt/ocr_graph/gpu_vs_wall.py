"""Detector + recogniser of the kernels OCR call: wall vs summed GPU kernel time and launch count (1080x1920 text_page).
Also the det wall with a manual CUDA graph (memory: graph pool reserved). usage: gpu_vs_wall.py REF..."""
import statistics
import sys
import time
import warnings

import torch
from torch.profiler import ProfilerActivity, profile

import fastforks
from fastforks.ocr import _runner as R
from fastforks.ocr._api import text_page

warnings.filterwarnings("ignore")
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
    return round(statistics.median(ts) * 1e3, 3)


def gpu(f):
    f()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        f()
        torch.cuda.synchronize()
    ev = [e for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    return round(sum(e.device_time for e in ev) / 1e3, 3), len(ev)


for ref in sys.argv[1:]:
    m = fastforks.load(ref, mode="kernels", device="cuda")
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
        det_f = r.det_graphs.forward if hasattr(r, "det_graphs") else r._detect
        out = {"det_wall": med(lambda: det_f(page)), "det_gpu_launches": gpu(lambda: det_f(page)),
               "rec_wall": med(lambda: [rec(x) for x in batches]), "rec_gpu_launches": gpu(lambda: [rec(x) for x in batches])}
        r0 = torch.cuda.memory_reserved()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            det_f(page)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            gout = det_f(page)
        out["det_graph_wall"] = med(g.replay)
        out["det_graph_equal"] = bool(torch.equal(gout, det_f(page)))
        out["graph_pool_reserved_mib"] = round((torch.cuda.memory_reserved() - r0) / 2**20)
    print(ref, out, flush=True)
    del m, r, g, gout
    torch.cuda.empty_cache()
