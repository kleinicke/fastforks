"""`ocr_levels.softmax_best` vs `F.softmax(x, -1).max(-1)` on the recogniser logits of the 1080x1920 text_page batches
(+ random logits with ties): mismatches, max |dp|, GPU ms (median of 3 x 20). usage: sb_bench.py REF..."""
import statistics
import sys
import warnings

import torch
import torch.nn.functional as F

import fastforks
from fastforks.kernels import ocr_levels
from fastforks.ocr import _runner as R
from fastforks.ocr._api import text_page

warnings.filterwarnings("ignore")
img = torch.from_numpy(text_page(1080, 1920)).permute(2, 0, 1).cuda()[None].contiguous()


def ms(f):
    for _ in range(3):
        f()
    out = []
    for _ in range(3):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(20):
            f()
        e1.record()
        torch.cuda.synchronize()
        out.append(e0.elapsed_time(e1) / 20)
    return round(statistics.median(out), 4)


def ref(x):
    p, k = F.softmax(x, -1).max(-1)
    return p.float(), k


def cmp(name, x, b=None):
    p0, k0 = ref(x if b is None else x + b)
    p1, k1 = ocr_levels.softmax_best(x, b)
    dp = (p0 - p1).abs()
    print(f"  {name} {tuple(x.shape)} k mismatches {(k0 != k1).sum().item()} p differ {(dp > 0).sum().item()} "
          f"max|dp| {dp.max().item():.2e}  ms softmax+max {ms(lambda: ref(x))} fused {ms(lambda: ocr_levels.softmax_best(x))}")


with torch.inference_mode():
    g = torch.Generator(device="cuda").manual_seed(0)
    for shape in [(6, 337, 18385), (5, 40, 97), (3, 7, 8)]:
        x = (torch.randn(shape, device="cuda", generator=g) * 4).half()
        x[..., 5] = x.max(-1).values  # exact ties
        x[..., 3] = x[..., 5] - 0.002  # fp16 near-ties
        cmp("random", x)
        cmp("random+bias", x, torch.randn(shape[-1], device="cuda", generator=g).half())
    for refn in sys.argv[1:]:
        r = fastforks.load(refn, mode="kernels", device="cuda")._runner
        bgr = r._levels(img)
        page = r._det_input(bgr)
        p = r.ctx.params
        quads = R.text_boxes(r._detect(page), tuple(bgr.shape[-2:]), box_threshold=p.box_threshold,
                             unclip_ratio=p.unclip_ratio, max_candidates=r.max_candidates, labels=r._labels)
        batches = [x for _, x in R.rec_batches(R.line_crops(bgr, quads, r._crop_quads), 6, r._rec_lines)]
        net = r.rec
        bias = r._rec_bias  # the program ends at the logits (`Program.logits_head`)
        probs = [F.softmax(net(x.half()) + bias, -1) for x in batches]
        print(refn, "bias", tuple(bias.shape))
        for x, pr in zip(batches, probs, strict=True):
            y = net(x.half())
            p0, k0 = pr.max(-1)
            p1, k1 = ocr_levels.softmax_best(y, bias)
            dp = (p0.float() - p1).abs()
            print(f"  {refn} {tuple(y.shape)} vs program probs: k mismatches {(k0 != k1).sum().item()} "
                  f"p differ {(dp > 0).sum().item()} max|dp| {dp.max().item():.2e}  ms add+softmax+max "
                  f"{ms(lambda y=y: ref(y + bias))} fused {ms(lambda y=y: ocr_levels.softmax_best(y, bias))}")
        del r
