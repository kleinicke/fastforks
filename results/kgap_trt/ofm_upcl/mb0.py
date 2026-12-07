"""Microbench of the OneFormer card-path mask post-processing (labels at image size) without the gated mask_up lib:
A = current strips (NCHW resizes per 16-query chunk, sigmoid into NCHW row strips, einsum, argmax);
variants: query chunk, channels-last resizes, channels-last strips + mm + argmax over the inner dim.
Shapes = oneformer-swinl-ade20k at 1080x1920 (masks [1, 250, 160, 288] -> 640x1152 -> crop 640x1138 -> 1080x1920).
Reports median ms (CUDA events, 5 warm-ups, 3 x median of 7), peak MiB over inputs, label / strip equality vs A."""
import statistics
import sys
from collections import deque

import torch
import torch.nn.functional as F

torch.manual_seed(0)
dev = "cuda"
Q, C = 250, 150
mh, mw = 160, 288
hp, wp, rh, rw = 640, 1152, 640, 1138
h, w = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (1080, 1920)
masks = (torch.randn(1, Q, mh, mw, device=dev) * 4).half()
probs_f = torch.rand(1, Q, C + 1, device=dev).softmax(-1)[..., :-1]
probs = torch.zeros(1, Q, 152, device=dev, dtype=torch.half)[..., :C]
probs.copy_(probs_f)
ROW = 1 << 26


def up(q, cl):
    if cl:
        q = q.contiguous(memory_format=torch.channels_last)
    u = F.interpolate(q, (hp, wp), mode="bilinear", align_corners=False)[..., :rh, :rw]
    return F.interpolate(u, (h, w), mode="bilinear", align_corners=False)


def nchw(qs, cl=False):
    step = max(1, ROW // (Q * w))
    out = torch.empty((h, w), device=dev, dtype=torch.int64)
    strips = deque((s, masks.new_empty((1, Q, min(step, h - s), w))) for s in range(0, h, step))
    for i, q in enumerate(masks.split(qs, dim=1)):
        lg = up(q, cl)
        q0 = i * qs
        for s, st in strips:
            torch.sigmoid(lg[..., s : s + st.shape[2], :], out=st[:, q0 : q0 + q.shape[1]])
        del lg
    res = []
    while strips:
        s, st = strips.popleft()
        sc = torch.einsum("bqc,bqhw->bchw", probs, st)
        out[s : s + st.shape[2]] = sc[0].argmax(0)
        res.append(st)
    return out, res


def clpath(qs, mm=True):
    """channels-last resizes, strips [rows, W, Q] (channels-last), class mm -> [rows*W, C], argmax over the inner dim."""
    step = max(1, ROW // (Q * w))
    out = torch.empty((h, w), device=dev, dtype=torch.int64)
    strips = deque((s, masks.new_empty((min(step, h - s), w, Q))) for s in range(0, h, step))
    for i, q in enumerate(masks.split(qs, dim=1)):
        lg = up(q, True)  # [1, q, h, w] channels-last
        lgv = lg[0].permute(1, 2, 0)  # [h, w, q] contiguous
        q0 = i * qs
        for s, st in strips:
            torch.sigmoid(lgv[s : s + st.shape[0]], out=st[..., q0 : q0 + q.shape[1]])
        del lg, lgv
    res = []
    p2 = probs[0]
    while strips:
        s, st = strips.popleft()
        sc = st.view(-1, Q) @ p2 if mm else torch.einsum("hwq,qc->hwc", st, p2)
        out[s : s + st.shape[0]] = sc.view(st.shape[0], w, C).argmax(-1)
        res.append(st.permute(2, 0, 1)[None])
    return out, res


def bench(fn):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    meds = []
    for _ in range(3):
        ts = []
        for _ in range(7):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            fn()
            b.record()
            torch.cuda.synchronize()
            ts.append(a.elapsed_time(b))
        meds.append(statistics.median(ts))
    return statistics.median(meds), (torch.cuda.max_memory_allocated() - base) / 2**20


with torch.inference_mode():
    ref_l, ref_s = nchw(16)
    variants = {f"A_nchw_q{q}": (lambda q=q: nchw(q)) for q in (16, 8, 32)}
    variants |= {f"B_clresize_q{q}": (lambda q=q: nchw(q, True)) for q in (16, 32, 64)}
    variants |= {f"C_clstrips_mm_q{q}": (lambda q=q: clpath(q)) for q in (16, 32, 64)}
    for name, fn in variants.items():
        lab, st = fn()
        same_l = (lab != ref_l).sum().item()
        same_s = all(torch.equal(x, y) for x, y in zip(st, ref_s))
        ms, pk = bench(fn)
        print(f"{name:22s} {h}x{w} {ms:8.3f} ms  peak {pk:7.1f} MiB  labels_differing {same_l}  strips_equal {same_s}", flush=True)
