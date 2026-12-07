"""mask_up microbench: OneFormer row strips of sigmoid(resize(crop(resize(masks)))) from the torch ops (the model's
chunked loop) vs `mask_up.sigmoid_rows`; bit-equality, max |diff|, time (median of 5 after 3 warm-ups) and peak over
the inputs. Real masks of one 1080 x 1920 call plus random masks at other sizes. usage: mb0.py REF"""
import statistics
import sys
import warnings

import torch
import torch.nn.functional as F

import fastforks
from fastforks._core.bench import BenchSize, bench_inputs
from fastforks.kernels import mask_up
from fastforks.segmentation.models.oneformer import model as om
from fastforks.shared.seginfer import resize, target_size

warnings.filterwarnings("ignore")
m = fastforks.load(sys.argv[1], mode="kernels", device="cuda")
prm = m._runner.ctx.params
net = m._runner.net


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


def strips_of(q, h, w, dev):
    step = max(1, om._ROW_CHUNK // (q * w))
    return [(s, torch.empty((1, q, min(step, h - s), w), device=dev, dtype=torch.float16)) for s in range(0, h, step)]


def torch_path(masks, mid, crop, size, strips):
    h, w = size
    qs = max(1, om._MASK_RESIZE_CHUNK // max(h * w, mid[0] * mid[1]))
    for i, qq in enumerate(masks.split(qs, dim=1)):
        up = F.interpolate(qq, mid, mode="bilinear", align_corners=False)[..., : crop[0], : crop[1]]
        lg = resize(up, size)
        for s, st in strips:
            torch.sigmoid(lg[..., s : s + st.shape[2], :], out=st[:, i * qs : i * qs + qq.shape[1]])


def kernel_path(masks, mid, crop, size, strips):
    for s, st in strips:
        mask_up.sigmoid_rows(masks, mid, crop, size, s, st)


cases = []
with torch.inference_mode():
    args, kw = bench_inputs(m, BenchSize(1080, 1920))
    cap = {}
    orig = net.forward
    net.forward = lambda x: cap.setdefault("o", orig(x))
    m(*args, **kw)
    net.forward = orig
    cases.append(("real", 1080, 1920, cap["o"][0].contiguous()))
    g = torch.Generator(device="cuda").manual_seed(0)
    for h, w in ((720, 1280), (1024, 2048), (512, 683), (480, 640), (333, 500), (2000, 3000)):
        rh, rw = target_size(h, w, prm.resize)
        hp, wp = -(-rh // prm.pad) * prm.pad, -(-rw // prm.pad) * prm.pad
        x = torch.randn((1, 250, hp // 4, wp // 4), device="cuda", generator=g, dtype=torch.float16) * 6
        cases.append(("rand", h, w, x))
    for kind, h, w, masks in cases:
        rh, rw = target_size(h, w, prm.resize)
        hp, wp = masks.shape[-2] * 4, masks.shape[-1] * 4
        mid, crop, size = (hp, wp), (rh, rw), (h, w)
        ok = mask_up.supported(masks, mid, crop, size)
        ref, got = strips_of(250, h, w, "cuda"), strips_of(250, h, w, "cuda")
        torch_path(masks, mid, crop, size, ref)
        t_t, p_t = timed(lambda: torch_path(masks, mid, crop, size, ref))
        if not ok:
            print(f"{kind} {h}x{w}: unsupported")
            continue
        for qp in (16, 32, 8) if len(sys.argv) > 2 else ():
            mask_up.QPER = qp
            for _, st in got:
                st.zero_()
            kernel_path(masks, mid, crop, size, got)
            nd = sum((a != b).sum().item() for (_, a), (_, b) in zip(ref, got))
            t_k, _ = timed(lambda: kernel_path(masks, mid, crop, size, got))
            print(f"   qper {qp}: {t_k:.3f} ms differing {nd} tile {mask_up._tile(masks, mid, crop, size)}")
        mask_up.QPER = 16
        kernel_path(masks, mid, crop, size, got)
        t_k, p_k = timed(lambda: kernel_path(masks, mid, crop, size, got))
        eq = sum((a != b).sum().item() for (_, a), (_, b) in zip(ref, got))
        md = max((a.float() - b.float()).abs().max().item() for (_, a), (_, b) in zip(ref, got))
        print(f"{kind} {h}x{w} masks {tuple(masks.shape)} mid {mid} crop {crop}: differing {eq} max|d| {md:.3g} | "
              f"torch {t_t:.3f} ms peak+{p_t:.0f} MiB | mask_up {t_k:.3f} ms peak+{p_k:.0f} MiB")
