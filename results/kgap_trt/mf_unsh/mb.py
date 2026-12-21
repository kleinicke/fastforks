"""megaflow head fuse prefix (pixel_unshuffle -> interpolate -> cat -> concat_project) micro-A/B on captured inputs.

    python mb.py   (1080x1920 bench input, kernels mode, eager)

Variants: base (upstream), nchw (cnn features made NCHW-contiguous before pixel_unshuffle), nchw_cl (nchw + the
interpolated maps made channels-last before the cat), clu (unshuffle written channels-last from the channels-last
input, interpolate channels-last). Median of 3 rounds x median of 5 (CUDA events), torch.equal vs base.
"""

import json
import statistics
import warnings

import torch
import torch.nn.functional as F

import fastforks
from fastforks._core import linux_graph_defaults as _g
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.flow.models.megaflow.net import flow_head as fh

warnings.filterwarnings("ignore")
_g.allows = lambda m, c=None: False
m = fastforks.load("megaflow", mode="kernels", device="cuda")
args, kw = bench_inputs(m, BenchSize(1080, 1920))
cap = {}
orig = fh.DPTHead.scratch_forward if hasattr(fh, "DPTHead") else None
cls = None
for v in vars(fh).values():
    if isinstance(v, type) and "scratch_forward" in vars(v):
        cls = v
o = cls.scratch_forward


def grab(self, features, add_size=None, cnn_features=None):
    cap.update(self=self, features=list(features), cnn=list(cnn_features))
    return o(self, features, add_size, cnn_features)


cls.scratch_forward = grab
with torch.inference_mode():
    m(*args, **kw)
cls.scratch_forward = o
s, (l1, l2, *_), cnn = cap["self"], cap["features"], cap["cnn"]
CL = torch.channels_last
info = {k: (tuple(t.shape), t.is_contiguous(), t.is_contiguous(memory_format=CL)) for k, t in
        (("cnn0", cnn[0]), ("cnn1", cnn[1]), ("l1", l1), ("l2", l2))}
print(json.dumps({"info": info, "w_cl": s.concat_project[0].weight.is_contiguous(memory_format=CL)}))


def unsh_cl(x, r):
    n, c, h, w = x.shape
    y = x.permute(0, 2, 3, 1).reshape(n, h // r, r, w // r, r, c).permute(0, 1, 3, 5, 2, 4).contiguous()
    return y.view(n, h // r, w // r, c * r * r).permute(0, 3, 1, 2)


def run(var):
    a, b = cnn
    if var in ("nchw", "nchw_cl"):
        a, b = a.contiguous(), b.contiguous()
    if var == "clu":
        u1, u2 = unsh_cl(a, 4), unsh_cl(b, 2)
    else:
        u1, u2 = F.pixel_unshuffle(a, 4), F.pixel_unshuffle(b, 2)
    c1 = fh.custom_interpolate(u1, size=l1.shape[-2:], mode="bilinear", align_corners=True)
    c2 = fh.custom_interpolate(u2, size=l2.shape[-2:], mode="bilinear", align_corners=True)
    if var == "nchw_cl":
        c1, c2 = c1.contiguous(memory_format=CL), c2.contiguous(memory_format=CL)
    return s.concat_project[0](torch.cat([c1, l1], 1)), s.concat_project[1](torch.cat([c2, l2], 1))


def bench(var):
    ts = []
    for _ in range(3):
        r = []
        for _ in range(5):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            run(var)
            e1.record()
            torch.cuda.synchronize()
            r.append(e0.elapsed_time(e1))
        ts.append(statistics.median(r))
    return round(statistics.median(ts), 3)


with torch.inference_mode():
    ref = run("base")
    for var in ("base", "nchw", "nchw_cl", "clu", "base"):
        for _ in range(3):
            out = run(var)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        ms = bench(var)
        pk = torch.cuda.max_memory_allocated() >> 20
        same = all(torch.equal(x, y) for x, y in zip(out, ref))
        md = max(float((x.float() - y.float()).abs().amax()) for x, y in zip(out, ref))
        print(json.dumps({"var": var, "ms": ms, "peak_mb": pk, "same": same, "maxdiff": md,
                          "out_cl": [x.is_contiguous(memory_format=CL) for x in out]}), flush=True)
