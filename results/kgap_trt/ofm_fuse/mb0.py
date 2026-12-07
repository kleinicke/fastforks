"""mask_up.classify (fused activation + class GEMM + argmax / scores) vs the current path (sigmoid_rows strips +
einsum with the aligned probs + per-chunk argmax): time (median of 5 after 3 warm-ups, CUDA events), peak over the
inputs, label flips, scores max |diff| / differing; the real masks of the 1080x1920 bench input plus random masks at
other sizes, class counts and query counts. usage: mb0.py"""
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
prm = r.ctx.params


def timed(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(5):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts), (torch.cuda.max_memory_allocated() - base) / 2**20


def ref_path(masks, probs, mid, crop, size, want_labels):
    h, w = size
    q = masks.shape[1]
    step = max(1, om._ROW_CHUNK // (q * w))
    block = masks.new_empty(q * min(step, h) * w)
    out = (torch.empty(size, device="cuda", dtype=torch.int64) if want_labels
           else masks.new_empty((1, probs.shape[2], h, w)))
    for r0 in range(0, h, step):
        stripe = block[: q * min(step, h - r0) * w].view(1, q, -1, w)
        mask_up.sigmoid_rows(masks, mid, crop, size, r0, stripe)
        s = torch.einsum("bqc,bqhw->bchw", probs, stripe)
        if want_labels:
            out[r0 : r0 + s.shape[2]] = s[0].argmax(0)
        else:
            out[:, :, r0 : r0 + s.shape[2]] = s
    return out


def fused(masks, probs, mid, crop, size, want_labels):
    out = (torch.empty(size, device="cuda", dtype=torch.int64) if want_labels
           else masks.new_empty((1, probs.shape[2], *size)))
    mask_up.classify(masks, probs, mid, crop, size, out)
    return out


with torch.inference_mode():
    cases = []
    args, kw = bench_inputs(m, BenchSize(1080, 1920))
    cap = {}
    orig = r.net.forward
    r.net.forward = lambda x: cap.setdefault("o", (orig(x), x.shape[-2:]))[0]
    m(*args, **kw)
    r.net.forward = orig
    (masks, classes), (hp, wp) = cap["o"]
    cases.append(("real", 1080, 1920, masks.contiguous(), class_probs(classes, masks.dtype)))
    g = torch.Generator(device="cuda").manual_seed(0)
    for (h, w), q, c in (((480, 640), 250, 150), ((720, 1280), 250, 150), ((333, 500), 250, 150), ((2000, 3000), 250, 150),
                         ((480, 640), 100, 133), ((480, 640), 37, 19), ((517, 701), 200, 150)):
        rh, rw = target_size(h, w, prm.resize)
        hp_, wp_ = -(-rh // prm.pad) * prm.pad, -(-rw // prm.pad) * prm.pad
        x = torch.randn((1, q, hp_ // 4, wp_ // 4), device="cuda", generator=g, dtype=torch.float16) * 6
        cl = torch.randn((1, q, c + 1), device="cuda", generator=g) * 3
        cases.append(("rand", h, w, x, class_probs(cl, torch.float16)))
    for kind, h, w, x, probs in cases:
        rh, rw = target_size(h, w, prm.resize)
        mid, crop, size = (x.shape[2] * 4, x.shape[3] * 4), (rh, rw), (h, w)
        if not mask_up.classify_supported(x, probs.shape[2], mid, crop, size):
            print(f"{kind} {h}x{w}: unsupported")
            continue
        lr = ref_path(x, probs, mid, crop, size, True)
        lf = fused(x, probs, mid, crop, size, True)
        sr = ref_path(x, probs, mid, crop, size, False)
        sf = fused(x, probs, mid, crop, size, False)
        dmax, ndiff = 0.0, 0
        for c0 in range(0, sr.shape[1], 8):
            d = (sr[:, c0:c0 + 8].float() - sf[:, c0:c0 + 8].float()).abs()
            dmax, ndiff = max(dmax, d.max().item()), ndiff + (d > 0).sum().item()
        del d
        consistent = (sf[0].argmax(0) == lf).all().item()
        flips = (lr != lf).sum().item()
        del sr, sf, lr, lf
        torch.cuda.empty_cache()
        tl_r, pl_r = timed(lambda: ref_path(x, probs, mid, crop, size, True))
        tl_f, pl_f = timed(lambda: fused(x, probs, mid, crop, size, True))
        ts_r, ps_r = timed(lambda: ref_path(x, probs, mid, crop, size, False))
        ts_f, ps_f = timed(lambda: fused(x, probs, mid, crop, size, False))
        print(f"{kind} {h}x{w} Q{x.shape[1]} C{probs.shape[2]}: labels flips {flips}/{h * w} "
              f"argmax(fused scores)==fused labels {consistent} | scores max|d| {dmax:.3g} "
              f"differing {ndiff / (h * w * probs.shape[2]):.2e} | labels ref {tl_r:.2f} ms +{pl_r:.0f} MiB fused {tl_f:.2f} ms "
              f"+{pl_f:.0f} MiB | scores ref {ts_r:.2f} ms +{ps_r:.0f} MiB fused {ts_f:.2f} ms +{ps_f:.0f} MiB", flush=True)
print(torch.cuda.get_device_name(), torch.__version__)
