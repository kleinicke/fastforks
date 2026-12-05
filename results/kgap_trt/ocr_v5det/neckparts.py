"""GPU times of the ppocrv5-server kernels neck pieces at 1088x1920 (median of 9). usage: neckparts.py REF"""
import statistics
import sys
import time
import warnings

import torch

import fastforks
from fastforks._optimize import conv_ops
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


def conv(x, w, res=None, stride=1):
    p = w.shape[-1] // 2
    return conv_ops.conv_fused(x, w, None, res, (p, p), (stride, stride), 0)


with torch.inference_mode():
    page = R.det_input(r._levels(img)).to(r.dtype)
    nk = r.det.neck
    feats = r.det.backbone(page)
    print("feats", [tuple(f.shape) for f in feats])
    tot = {}
    for i, c in enumerate(feats):
        tot[f"ins{i}"] = med(lambda: conv(c, nk.ins[i]))
    ins = [conv(c, w) for c, w in zip(feats, nk.ins)]
    for i, t in enumerate(ins):
        tot[f"inp{i} 9x9"] = med(lambda: conv(t, nk.inp[i]))
    ps = [conv(t, w) for t, w in zip(ins, nk.inp)]
    for i in range(3):
        tot[f"head{i}"] = med(lambda: conv(ps[i], nk.head[i], ps[i + 1], 2))
    for i, t in enumerate(ps):
        tot[f"lat{i} 9x9"] = med(lambda: conv(t, nk.lat[i]))
        tot[f"incl{i}"] = med(lambda: nk.incl[i](t))
    tot["neck"] = med(lambda: nk(feats))
    print(" ".join(f"{k}={v:.2f}" for k, v in tot.items()))
    print("sum parts", round(sum(v for k, v in tot.items() if k != "neck"), 2))
