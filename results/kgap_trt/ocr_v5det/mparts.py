"""GPU times (CUDA events, 20 back-to-back calls) of the ppocrv5-mobile kernels detector's convs at 1088x1920.
usage: mparts.py REF"""
import sys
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


def us(f, n=20):
    for _ in range(3):
        f()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n):
        f()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / n * 1e3


rows = []
with torch.inference_mode():
    page = R.det_input(r._levels(img)).to(r.dtype)
    bb, nk, hd = r.det.backbone, r.det.neck, r.det.head
    x = bb.conv1(page)
    rows.append(("stem", tuple(page.shape), us(lambda: bb.conv1(page))))
    for si, stage in enumerate(bb.blocks):
        for bi, blk in enumerate(stage):
            rows.append((f"b{si}.{bi} dw", tuple(x.shape), us(lambda: blk.dw_conv(x))))
            y = blk.dw_conv(x)
            if not isinstance(blk.se, torch.nn.Identity):
                rows.append((f"b{si}.{bi} se", tuple(y.shape), us(lambda: blk.se(y))))
                y = blk.se(y)
            rows.append((f"b{si}.{bi} pw", tuple(y.shape), us(lambda: blk.pw_conv(y))))
            x = blk.pw_conv(y)
    feats = bb(page)
    for i, (c, (w, b, se)) in enumerate(zip(feats, nk.ins)):
        wi, bi = w.half()[..., None, None], b.half()
        rows.append((f"ins{i}", tuple(c.shape), us(lambda: conv_ops.conv_fused(c, wi, bi, None, (0, 0), (1, 1), 0))))
        rows.append((f"mean{i}", tuple(c.shape), us(lambda: c.mean((2, 3), dtype=torch.float32))))
    for i, (c, (w, b, se)) in enumerate(zip(feats, nk.ins)):
        t = conv_ops.conv_fused(c, w.half()[..., None, None], b.half(), None, (0, 0), (1, 1), 0)
        rows.append((f"inp{i}", tuple(t.shape), us(lambda: conv_ops.conv_fused(t, nk.inp[i][0], None, None, (1, 1), (1, 1), 0))))
    neck = nk(feats)
    rows.append(("neck", tuple(feats[0].shape), us(lambda: nk(feats))))
    h1 = conv_ops.conv_fused(neck, *hd.conv1, None, (1, 1), (1, 1), 1)
    rows.append(("head conv1", tuple(neck.shape), us(lambda: conv_ops.conv_fused(neck, *hd.conv1, None, (1, 1), (1, 1), 1))))
    rows.append(("head conv2", tuple(h1.shape), us(lambda: conv_ops.conv_fused(h1, *hd.conv2, None, (0, 0), (1, 1), 1))))
    rows.append(("head", tuple(neck.shape), us(lambda: hd(neck))))
    rows.append(("det", tuple(page.shape), us(lambda: r.det(page))))
for k, s, t in rows:
    print(f"{k:14s} {str(s):24s} {t:8.1f} us")
print("sum convs+dw", round(sum(t for k, _, t in rows if k.split()[-1] in ("dw", "pw", "se") or k[:3] in ("ins", "inp", "ste")), 1))
