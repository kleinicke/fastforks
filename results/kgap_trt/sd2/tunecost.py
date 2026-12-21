"""Wall time of each tuned geometry on a model's first call (`CudnnHalfConv._tuned`). usage: tunecost.py REF H W"""

import sys
import time
import warnings

import torch

import fastforks
from fastforks._core.bench import synthetic_image
from fastforks.kernels import cudnn_hacc

warnings.filterwarnings("ignore")
ref, hh, ww = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rows = []
orig = cudnn_hacc.CudnnHalfConv._tuned


def timed(self, g, yshape, x, w, y, *, b=None):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    e = orig(self, g, yshape, x, w, y, b=b)
    torch.cuda.synchronize()
    rows.append((time.perf_counter() - t0, tuple(x.shape), tuple(w.shape), 2 * y.numel() * w[0].numel() / 1e9))
    return e


cudnn_hacc.CudnnHalfConv._tuned = timed
m = fastforks.load(ref, mode="kernels", device="cuda")
img = synthetic_image(hh, ww, torch.device("cuda"))
with torch.inference_mode():
    t0 = time.perf_counter()
    m(img)
    torch.cuda.synchronize()
    first = time.perf_counter() - t0
for s, xs, ws, gf in sorted(rows, reverse=True):
    print(f"{s * 1e3:7.1f} ms  x{list(xs)} w{list(ws)} {gf:.1f} GFLOP")
print(f"{len(rows)} tuned geometries, {sum(r[0] for r in rows):.3f} s of a {first:.3f} s first call")
