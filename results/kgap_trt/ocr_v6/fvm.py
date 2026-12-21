"""Prototype: PP-OCRv6 recogniser (channels-last Program) steps on fvm_conv: pointwise_act -> lin/conv_fused epilogue,
depthwise 3x3 -> dwconv, k x k conv2d -> conv_fused. usage: fvm.py REF [pw,dw,conv]  -> before/after rec + full, diffs."""
import os
import statistics
import sys
import time
import warnings

import torch

import fastforks
from fastforks._optimize import conv_ops
from fastforks.kernels import fvm_conv
from fastforks.ocr import _runner as R
from fastforks.ocr._api import text_page
from fastforks.ocr.models.ppocrv6 import net as N

warnings.filterwarnings("ignore")
ref = sys.argv[1]
which = set((sys.argv[2] if len(sys.argv) > 2 else "pw,dw,conv").split(","))
CL = torch.channels_last
ACT = {"none": 0, "relu": 1, "gelu": 5}


def fvm_pw(x, w, bias, residual=None, *, act):
    if not N._nhwc(x) or (residual is not None and not (N._nhwc(residual) and residual.shape[1] == w.shape[0])):
        return N._pointwise_act(x, w, bias, residual, act=act)
    return conv_ops.conv_fused(x, w, bias.reshape(-1), residual if act == "residual" else None, [0, 0], [1, 1],
                               0 if act == "residual" else ACT[act])


def fvm_dw(x, w, bias, *, strides, pad, **_):
    return conv_ops.dwconv(x, w, bias, strides, pad, 0)


def fvm_cv(x, w, bias, *, strides, pad, **_):
    return conv_ops.conv_fused(x, w, bias, None, pad, strides, 0)


N._OPS["fvm_pw"], N._OPS["fvm_dw"], N._OPS["fvm_cv"] = fvm_pw, fvm_dw, fvm_cv


def patch(net):
    cnt = {"pw": 0, "dw": 0, "cv": 0}
    steps = []
    for name, ins, attrs, outs in net.steps:
        w = getattr(net, net.bufs[ins[1]]) if len(ins) > 1 and ins[1] in net.bufs else None
        if name == "pointwise_act" and "pw" in which and w.shape[0] % 8 == 0 and w.shape[1] % 8 == 0 and attrs["act"] in (*ACT, "residual"):
            wn = f"fvm_w{ins[1]}"
            net.register_buffer(wn, w.contiguous(memory_format=CL))
            net.bufs[-ins[1]] = wn
            steps.append(("fvm_pw", [ins[0], -ins[1], *ins[2:]], attrs, outs)); cnt["pw"] += 1
            continue
        if name in N._CONV_OPS and w is not None and len(ins) == 3 and attrs["padding_algorithm"] == "EXPLICIT" \
                and list(attrs["dilations"]) == [1, 1] and w.shape[0] % 8 == 0:
            g, k = attrs["groups"], w.shape[0]
            pad = list(N._pad(attrs["paddings"]))
            b = getattr(net, net.bufs[ins[2]]).reshape(-1).contiguous()
            if g == k and w.shape[1] == 1 and "dw" in which and (not os.environ.get("DWS") or list(attrs["strides"]) != [1, 1]):
                wn = f"fvm_w{ins[1]}"
                net.register_buffer(wn, w[:, 0].permute(1, 2, 0).contiguous()); net.bufs[-ins[1]] = wn
                net.register_buffer(wn + "b", b); net.bufs[-ins[2]] = wn + "b"
                steps.append(("fvm_dw", [ins[0], -ins[1], -ins[2]], {"strides": list(attrs["strides"]), "pad": pad}, outs)); cnt["dw"] += 1
                continue
            if g == 1 and w.shape[1] % 8 == 0 and "conv" in which:
                net.register_buffer(f"fvm_b{ins[2]}", b); net.bufs[-ins[2]] = f"fvm_b{ins[2]}"
                steps.append(("fvm_cv", [ins[0], ins[1], -ins[2]], {"strides": list(attrs["strides"]), "pad": pad}, outs)); cnt["cv"] += 1
                continue
        steps.append((name, ins, attrs, outs))
    net.steps = steps
    return cnt


def med(f, rounds=3, n=5, warm=3):
    for _ in range(warm):
        f()
    meds = []
    for _ in range(rounds):
        ts = []
        for _ in range(n):
            torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        meds.append(statistics.median(ts))
    return statistics.median(meds) * 1e3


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
    out0 = m(img)[0]
    ref_rec = [rec(x).float() for x in batches]
    t0 = (med(lambda: m(img)), med(lambda: [rec(x) for x in batches]))
    fvm_conv.load(img.device)
    print("patched", patch(r.rec), flush=True)
    r.release_graphs()
    new_rec = [rec(x).float() for x in batches]
    out1 = m(img)[0]
    torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
    t1 = (med(lambda: m(img)), med(lambda: [rec(x) for x in batches]))
    peak = (torch.cuda.max_memory_allocated() - base) / 2**20
    print(f"{ref} {sorted(which)} full/rec before {t0[0]:.2f}/{t0[1]:.2f} ms -> after {t1[0]:.2f}/{t1[1]:.2f} (peak {peak:.0f} MiB)")
    am = lambda a, b: sum((x.argmax(-1) != y.argmax(-1)).sum().item() for x, y in zip(a, b))
    print("rec max|d| prob", max((a - b).abs().max().item() for a, b in zip(ref_rec, new_rec)), "argmax old/new", am(ref_rec, new_rec))
    f32 = fastforks.load(ref, mode="portable", device="cuda", dtype="float32")
    rec32 = [f32._runner._recognise(x.float()).float() for x in batches]
    o32 = f32(img)[0]
    print("argmax vs fp32: old", am(ref_rec, rec32), "new", am(new_rec, rec32), "of", sum(x.shape[0] * x.shape[1] for x in rec32))
    print("texts old==new", out0.texts == out1.texts, "old==fp32", out0.texts == o32.texts, "new==fp32", out1.texts == o32.texts)
    if os.environ.get("PROF"):
        from torch.profiler import ProfilerActivity, profile
        f = lambda: [rec(x) for x in batches]
        f(); torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            f(); torch.cuda.synchronize()
        agg = {}
        for e in prof.events():
            if e.device_type == torch.autograd.DeviceType.CUDA:
                a = agg.setdefault(e.name[:100], [0.0, 0]); a[0] += e.device_time / 1e3; a[1] += 1
        print(f"== rec kernel sum {sum(a[0] for a in agg.values()):.2f} ms")
        for k, (t, n) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:18]:
            print(f"  {t:7.3f} {n:4d}x {k}")
