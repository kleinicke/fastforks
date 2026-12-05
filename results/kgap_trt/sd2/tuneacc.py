"""Error of each tuned conv + bias plan vs the first plan (both vs float32 torch) on one model call.

usage: tuneacc.py REF H W  -> per geometry: tuned plan name, rel. mean / max |diff| of first and tuned plan
"""

import sys
import warnings

import torch
import torch.nn.functional as F

import fastforks
from fastforks._core.bench import synthetic_image
from fastforks.kernels import cudnn_hacc
from fastforks.kernels.cudnn_hacc import _backend as B

warnings.filterwarnings("ignore")
ref, hh, ww = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
orig = cudnn_hacc.CudnnHalfConv.conv
seen = set()


def err(y, want):
    d = (y.float() - want).abs()
    s = want.abs().mean()
    return float(d.mean() / s), float(d.max() / s)


def check(self, x, w, b, padding, stride, dilation=None, **kw):
    y = orig(self, x, w, b, padding, stride, dilation, **kw)
    key = (tuple(x.shape), tuple(w.shape), tuple(padding), tuple(stride))
    if kw.get("tune") and key not in seen:
        seen.add(key)
        first = orig(self, x, w, b, padding, stride, dilation, fuse_bias=kw.get("fuse_bias", False))
        want = F.conv2d(x.float(), w.float(), None if b is None else b.float(), stride, padding, dilation or 1)
        e = next(p for k, p in self._plans.items() if k[0].endswith("_tuned") and k[1] == x.shape and k[2] == w.shape)
        eng, _ = B.engine_info(e.cfg)
        ef, et = err(first, want), err(y, want)
        flag = "  <<<" if et[0] > 1.5 * ef[0] else ""
        print(f"x{list(x.shape)} w{list(w.shape)} s{list(stride)} {B.name(eng, B.knobs(e.cfg))}: first mean {ef[0]:.2e}"
              f" max {ef[1]:.2e} | tuned mean {et[0]:.2e} max {et[1]:.2e}{flag}")
    return y


cudnn_hacc.CudnnHalfConv.conv = check
m = fastforks.load(ref, mode="kernels", device="cuda")
with torch.inference_mode():
    m(synthetic_image(hh, ww, torch.device("cuda")))
