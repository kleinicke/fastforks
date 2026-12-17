"""Prototype: PP-LCNetV3 rep layers on fvm kernels (dwconv2 / pw / conv_fused + hardswish epilogue), channels-last.
usage: fvm.py REF [det|rec|both]  -> A/B timings of rec batches / det / full call, max diff, texts equal."""
import statistics
import os
import sys
import time
import types
import warnings

import torch

import fastforks
from fastforks._optimize import ops
from fastforks.ocr import _runner as R
from fastforks.ocr._api import text_page
from fastforks.ocr.models.ppocrv5.net.backbones import _RepLayer

warnings.filterwarnings("ignore")
ref = sys.argv[1]
which = sys.argv[2] if len(sys.argv) > 2 else "rec"
CL = torch.channels_last
DEBUG = False


def patch(net):
    n = 0
    for m in net.modules():
        if not isinstance(m, _RepLayer):
            continue
        conv = m.conv
        assert m.lab.consts == (1.0, 0.0)
        act = 4 if m.act else 0
        aff = m.act_lab.consts if m.act_lab is not None else (1.0, 0.0)
        c = conv.in_channels
        dw = conv.groups == c and c > 1
        if dw:
            m.w_rsc = conv.weight.data[:, 0].permute(1, 2, 0).contiguous()
        else:
            m.w_cl = conv.weight.data.contiguous(memory_format=CL)
        k = conv.out_channels
        m.sc = torch.full((k,), aff[0], device=conv.weight.device)
        m.sh = torch.full((k,), aff[1], device=conv.weight.device)
        m.ident = aff == (1.0, 0.0)

        def fwd(self, x, dw=dw, act=act):
            cv = self.conv
            if dw:
                y = (ops.dwconv if os.environ.get("DW1") else ops.dwconv2)(x, self.w_rsc, cv.bias, cv.stride, cv.padding, act)
            elif cv.kernel_size == (1, 1) and cv.stride == (1, 1):
                y = ops.pw(x.contiguous(memory_format=CL), self.w_cl, cv.bias, None, act)
            else:
                y = ops.conv_fused(x, self.w_cl, cv.bias, None, cv.padding, cv.stride, act)
            y = y if self.ident else ops.affine_act(y, self.sc, self.sh, 0)
            if DEBUG:
                y0 = _RepLayer.forward(self, x)
                d = (y.float() - y0.float()).abs().max().item()
                print(f"  {'dw' if dw else 'pw'} k{cv.kernel_size} s{cv.stride} {tuple(x.shape)} act{act} max|d| {d:.4g} "
                      f"ref max {y0.abs().max().item():.4g}")
            return y

        m.forward = types.MethodType(fwd, m)
        n += 1
    return n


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
    rec = r._page_recogniser(page)
    out0 = m(img)
    ref_rec = [rec(x).float() for x in batches]
    ref_det = r._detect(page).float()
    t0 = (med(lambda: m(img)), med(lambda: r._detect(page)), med(lambda: [rec(x) for x in batches]))
    ops.libraries(img.device)
    if which in ("rec", "both"):
        print("patched rec", patch(r.rec))
    if which in ("det", "both"):
        print("patched det", patch(r.det))
    r.release_graphs()
    DEBUG = True
    rec(batches[0])
    DEBUG = False
    new_rec = [rec(x).float() for x in batches]
    new_det = r._detect(page).float()
    out1 = m(img)
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    t1 = (med(lambda: m(img)), med(lambda: r._detect(page)), med(lambda: [rec(x) for x in batches]))
    peak = (torch.cuda.max_memory_allocated() - base) / 2**20
    print(f"{ref} before full/det/rec {t0[0]:.2f}/{t0[1]:.2f}/{t0[2]:.2f} ms -> after {t1[0]:.2f}/{t1[1]:.2f}/{t1[2]:.2f} "
          f"(peak over resident {peak:.0f} MiB)")
    print("rec max|d| prob", max((a - b).abs().max().item() for a, b in zip(ref_rec, new_rec)),
          "argmax diff", sum((a.argmax(-1) != b.argmax(-1)).sum().item() for a, b in zip(ref_rec, new_rec)),
          "det max|d|", (ref_det - new_det).abs().max().item())
    o0, o1 = out0[0], out1[0]
    f32 = fastforks.load(ref, mode="portable", device="cuda", dtype="float32")
    o32 = f32(img)[0]
    rec32 = [f32._runner._recognise(x.float()).float() for x in batches]
    am = lambda a, b: sum((x.argmax(-1) != y.argmax(-1)).sum().item() for x, y in zip(a, b))
    print("argmax diffs vs fp32 portable rec: old", am(ref_rec, rec32), "new", am(new_rec, rec32))
    print("texts: old==new", o0.texts == o1.texts, "old==fp32", o0.texts == o32.texts, "new==fp32", o1.texts == o32.texts,
          len(o0.texts), len(o32.texts))
    for a, b, c in zip(o0.texts, o1.texts, o32.texts):
        if not a == b == c:
            print("   old", repr(a), "new", repr(b), "fp32", repr(c))
    if os.environ.get("PROF"):
        from torch.profiler import ProfilerActivity, profile
        for name, f in (("rec", lambda: [rec(x) for x in batches]), ("det", lambda: r._detect(page))):
            f()
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                f()
                torch.cuda.synchronize()
            agg = {}
            for e in prof.events():
                if e.device_type != torch.autograd.DeviceType.CUDA:
                    continue
                a = agg.setdefault(e.name[:100], [0.0, 0])
                a[0] += e.device_time / 1e3
                a[1] += 1
            print(f"== {name}: kernel sum {sum(a[0] for a in agg.values()):.2f} ms")
            for k, (t, n) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:22]:
                print(f"  {t:7.3f} {n:4d}x {k}")
