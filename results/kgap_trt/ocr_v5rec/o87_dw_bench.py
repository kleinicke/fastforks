"""O87: ppocrv5 depthwise layers: fvm_conv dwconv (+ affine_act, + slice copy) vs ocr_levels.depthwise_nhwc (act 4,
affine, row stride 2, K 3, output slice). Shapes from one rec batch and the det page; bitwise check. usage: o87_dw_bench.py REF"""
import statistics
import sys
import time
import warnings

import torch

import fastforks
from fastforks._optimize import conv_ops
from fastforks.kernels import ocr_levels
from fastforks.ocr import _runner as R
from fastforks.ocr._api import text_page
from fastforks.ocr.models.ppocrv5 import model as M

warnings.filterwarnings("ignore")
m = fastforks.load(sys.argv[1], mode="kernels", device="cuda")
r = m._runner
img = torch.from_numpy(text_page(1080, 1920)).permute(2, 0, 1).cuda()[None].contiguous()
seen = {}


def hook(mod, inp, out):
    x = inp[0]
    key = (tuple(x.shape), tuple(mod.weight.shape), tuple(mod.stride), tuple(mod.padding))
    if key not in seen:
        seen[key] = [mod, x.clone(memory_format=torch.channels_last), 0]
    seen[key][2] += 1


hs = [mod.register_forward_hook(hook) for net in (r.det, r.rec) for mod in net.modules()
      if isinstance(mod, (M._FvmConvBN, M._FvmRep)) and mod.depthwise]


def med(f, n=5, rounds=3, warm=3):
    for _ in range(warm):
        f()
    rs = []
    for _ in range(rounds):
        ts = []
        for _ in range(n):
            torch.cuda.synchronize()
            t = time.perf_counter()
            f()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        rs.append(statistics.median(ts))
    return statistics.median(rs) * 1e6


with torch.inference_mode():
    bgr = r._levels(img)
    page = R.det_input(bgr)
    r._detect(page)
    quads = R.text_boxes(r._detect(page), tuple(bgr.shape[-2:]), box_threshold=r.ctx.params.box_threshold,
                         unclip_ratio=r.ctx.params.unclip_ratio, max_candidates=r.max_candidates, labels=r._labels)
    crops = R.line_crops(bgr, quads, r._crop_quads)
    x0 = next(x for _, x in R.rec_batches(crops, 6, r._rec_lines))
    rec = r._page_recogniser(page)
    rec(x0)
    for h in hs:
        h.remove()
    tot0 = tot1 = 0.0
    for (xs, ws, st, pd), (mod, x, cnt) in seen.items():
        aff = mod.consts if isinstance(mod, M._FvmRep) else None

        def old():
            y = conv_ops.dwconv(x, mod.weight, mod.bias, mod.stride, mod.padding, mod.act)
            return y if aff is None else conv_ops.affine_act(y, *mod.affine, 0)

        def new():
            return ocr_levels.depthwise_nhwc(x, mod.weight, mod.bias, tuple(pd), mod.act, stride=st, affine=aff)

        y0 = old()
        y1 = new()
        ys = y0.shape
        buf = torch.empty((ys[0], ys[1] * 3, ys[2], ys[3]), dtype=x.dtype, device=x.device,
                          memory_format=torch.channels_last)[:, ys[1]:2 * ys[1]]
        y2 = ocr_levels.depthwise_nhwc(x, mod.weight, mod.bias, tuple(pd), mod.act, stride=st, affine=aff, out=buf) if y1 is not None else None
        t0 = med(old)
        t1 = med(new) if y1 is not None else float("nan")
        eq = (torch.equal(y0, y1), torch.equal(y0, buf)) if y1 is not None else None
        tot0 += cnt * t0
        tot1 += cnt * (t1 if y1 is not None else t0)
        print(f"x {xs} w {ws} s {st} p {pd} act {mod.act} affine {aff is not None} x{cnt}: old {t0:.1f} us, "
              f"dw_nhwc {t1:.1f} us, bitwise (packed, slice) {eq}", flush=True)
    print(f"sum over layers x count: old {tot0:.0f} us, new {tot1:.0f} us")
