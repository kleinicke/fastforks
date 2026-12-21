"""Per-step listing of a PP-OCRv6 kernels program (rec on one line batch or det on the page): op, shapes, layout, ms.
usage: [CL=1] steps.py REF [rec|det]"""
import sys
import time
import warnings
from collections import defaultdict

import torch

import fastforks
from fastforks.ocr import _runner as R
from fastforks.ocr._api import text_page
from fastforks.ocr.models.ppocrv6 import net as N

warnings.filterwarnings("ignore")
ref, which = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "rec"
m = fastforks.load(ref, mode="kernels", device="cuda")
r = m._runner
img = torch.from_numpy(text_page(1080, 1920)).permute(2, 0, 1).cuda()[None].contiguous()
with torch.inference_mode():
    bgr = r._levels(img)
    page = R.det_input(bgr)
    pred = r._detect(page)
    p = r.ctx.params
    quads = R.text_boxes(pred, tuple(bgr.shape[-2:]), box_threshold=p.box_threshold, unclip_ratio=p.unclip_ratio,
                         max_candidates=r.max_candidates, labels=r._labels)
    batches = [x for _, x in R.rec_batches(R.line_crops(bgr, quads, r._crop_quads), 6, r._rec_lines)]
    net = r.rec if which == "rec" else r.det
    x0 = batches[0] if which == "rec" else page
    if which == "det" and __import__("os").environ.get("CL"):  # the channels-last + fvm_convs prototype (det_cl.py)
        net.steps = [("depthwise_conv2d" if n == "depthwise9" else n, i, a, o) for n, i, a, o in net.steps]
        net.channels_last()
        net.fvm_convs()
    # replay the program with per-step timing (no graphs)
    from fastforks._core.half import fp16_accumulate
    def lay(t):
        if not isinstance(t, torch.Tensor):
            return "-"
        cl = "CL" if N._nhwc(t) else ("C" if t.is_contiguous() else "S")
        return f"{tuple(t.shape)}{cl}"
    tot = defaultdict(float)
    with fp16_accumulate() if which == "rec" else torch.no_grad():
        for rep in range(2):
            env = {net.input_id: x0.to(r.dtype).contiguous(memory_format=net.memory_format)}
            rows = []
            for (name, ins, attrs, outs), drop in zip(net.steps, net._release):
                args = [env[i] if i in env else getattr(net, net.bufs[i]) if i in net.bufs else net.consts[i] for i in ins]
                torch.cuda.synchronize(); t = time.perf_counter()
                env[outs[0]] = N._OPS[name](*args, **attrs)
                torch.cuda.synchronize(); dt = (time.perf_counter() - t) * 1e3
                if rep:
                    a = {k: v for k, v in attrs.items() if k in ("strides", "paddings", "groups", "act", "dilations", "approximate")}
                    rows.append((dt, name, [lay(a_) for a_ in args[:3]], lay(env[outs[0]]), a))
                    tot[name] += dt
                for i in drop:
                    env.pop(i, None)
    for dt, name, ins, out, a in rows:
        if dt > 0.05:
            print(f"{dt:7.3f} {name:16s} {ins} -> {out} {a}")
    print("totals:", {k: round(v, 2) for k, v in sorted(tot.items(), key=lambda kv: -kv[1])})
