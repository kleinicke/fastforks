"""OneFormer post-processing class GEMM with fp16 accumulation (torch allow_fp16_accumulation) vs the fp32-accumulate
default: time of the mask_up + einsum + argmax loop, label flips and max |score diff|, on the real masks of the bench
input and two random images at 1080x1920. usage: mb2.py"""
import statistics
import warnings

import torch

import fastforks
from fastforks._core import cards as _c
from fastforks._core import linux_graph_defaults as _g
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.kernels import mask_up
from fastforks.segmentation.models.oneformer import model as om
from fastforks.shared.seginfer import class_probs, target_size

warnings.filterwarnings("ignore")
_a = _g.allows
_g.allows = lambda m, c=None: c is not None or _a(m, c)
_o = _c.ModelCard.kernel_libs_on
_c.ModelCard.kernel_libs_on = lambda s, d: (*_o(s, d), "mask_up")
m = fastforks.load("oneformer-swinl-ade20k", mode="kernels", device="cuda")
r = m._runner
h, w = 1080, 1920
args, kw = bench_inputs(m, BenchSize(h, w))
g = torch.Generator(device="cuda").manual_seed(1)
ims = [args] + [[torch.rand(a.shape, generator=g, device="cuda").to(a.dtype) if a.is_floating_point() else a for a in args] for _ in range(2)]


def post(masks, classes, hp, wp, rh, rw, fp16acc):
    torch.backends.cuda.matmul.allow_fp16_accumulation = fp16acc
    probs = class_probs(classes, masks.dtype)
    step = max(1, om._ROW_CHUNK // (masks.shape[1] * w))
    block = masks.new_empty(masks.shape[1] * min(step, h) * w)
    out = torch.empty((h, w), device="cuda", dtype=torch.int64)
    sc = []
    for r0 in range(0, h, step):
        stripe = block[: masks.shape[1] * min(step, h - r0) * w].view(1, masks.shape[1], -1, w)
        mask_up.sigmoid_rows(masks, (hp, wp), (rh, rw), (h, w), r0, stripe)
        s = torch.einsum("bqc,bqhw->bchw", probs, stripe)
        out[r0 : r0 + s.shape[2]] = s[0].argmax(0)
        sc.append(s[0, :, :2].clone())
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    return out, torch.cat(sc, 1)


def timed(fn):
    for _ in range(3):
        fn()
    ts = []
    for _ in range(5):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)


with torch.inference_mode():
    for i, a in enumerate(ims):
        cap = {}
        orig = r.net.forward
        r.net.forward = lambda x: cap.setdefault("o", (orig(x), x.shape[-2:]))[0]
        full = m(*a, **kw).labels[0]
        r.net.forward = orig
        (masks, classes), (hp, wp) = cap["o"]
        masks = masks.contiguous()
        rh, rw = target_size(h, w, r.ctx.params.resize)
        l32, s32 = post(masks, classes, hp, wp, rh, rw, False)
        l16, s16 = post(masks, classes, hp, wp, rh, rw, True)
        t32 = timed(lambda: post(masks, classes, hp, wp, rh, rw, False))
        t16 = timed(lambda: post(masks, classes, hp, wp, rh, rw, True))
        print(f"input {i}: fp32acc {t32:.2f} ms (labels vs model differing {(l32 != full).sum().item()}) | fp16acc {t16:.2f} ms "
              f"label flips {(l16 != l32).sum().item()}/{l32.numel()} max|score d| {(s16.float() - s32.float()).abs().max().item():.3g}",
              flush=True)
print(torch.cuda.get_device_name(), torch.__version__)
