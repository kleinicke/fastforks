"""Wall time of the parts of one kernels-mode detection call (graphs on, bench input): the whole call, the input step,
the graph replay, the postprocess (median of 3 rounds x median of 20, synchronised).
usage: walls.py REF H W"""
import statistics
import sys
import time
import warnings

import torch

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs

warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
m = fastforks.load(ref, mode="kernels", device="cuda")
r = m._runner
args, kw = bench_inputs(m, BenchSize(h, w, 8))
img = args[0] if args else next(iter(kw.values()))
print(type(img), getattr(img, "shape", None), kw.keys())


def wall(fn, n=20):
    meds = []
    for _ in range(3):
        ts = []
        for _ in range(n):
            torch.cuda.synchronize()
            t = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        meds.append(statistics.median(ts))
    return round(statistics.median(meds) * 1e3, 3)


with torch.inference_mode():
    for _ in range(5):
        m(*args, **kw)
    x = r._input(r._last_images, r.ctx.params.size) if hasattr(r, "_last_images") else None
    orig_in, orig_fw = r._input, r._forward
    cap = {}

    def spy_in(images, size):
        cap["images"] = images
        cap["x"] = orig_in(images, size)
        return cap["x"]

    r._input = spy_in
    m(*args, **kw)
    r._input = orig_in
    images, x = cap["images"], cap["x"]
    p = r.ctx.params
    print("images", tuple(images.shape), images.dtype, "x", tuple(x.shape), x.dtype)
    res = {"call": wall(lambda: m(*args, **kw)), "input": wall(lambda: r._input(images, p.size)),
           "forward": wall(lambda: r._forward(x)), "detect_batch": wall(lambda: r.detect_batch(images, p.score_threshold))}
    logits, boxes = r._forward(x)

    def post():
        scores, idx = logits.float().sigmoid().flatten(1).topk(p.num_queries)
        labels, query = idx % p.num_classes, idx // p.num_classes
        cx, cy, bw, bh = boxes.float().gather(1, query[..., None].expand(-1, -1, 4)).unbind(-1)
        return scores, labels, torch.stack((cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2), -1)

    res["post_kernels"] = wall(post)
print(ref, f"{h}x{w}", res)
