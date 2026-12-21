"""torch_resize vs F.interpolate: bit-equality over random sizes / dtypes, then GPU time (CUDA-graph replays) of the u2net
pre / post resizes at 1080 x 1920. usage: tr_probe.py [quick]"""
import sys

import torch
import torch.nn.functional as F

from fastforks.kernels import torch_resize as tr

torch.manual_seed(0)
dev = "cuda"
bad = 0
TINY = 1e-8


def eq(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.view(torch.int32 if a.dtype == torch.float32 else
                                                                            torch.int16),
                                                                     b.view(torch.int32 if b.dtype == torch.float32 else
                                                                            torch.int16))


def report(name, a, b):
    global bad
    if not eq(a, b):
        bad += 1
        d = (a.float() - b.float()).abs()
        print("MISMATCH", name, f"max {d.max().item():.3g} n {(d > 0).sum().item()} / {d.numel()}")


cases = [((1, 3, 1080, 1920), (320, 320)), ((1, 1, 320, 320), (1080, 1920)), ((2, 3, 480, 640), (320, 320)),
         ((1, 3, 333, 517), (320, 320)), ((1, 3, 320, 320), (1024, 1024)), ((1, 3, 64, 48), (37, 91)),
         ((1, 2, 1000, 1000), (317, 211)), ((1, 3, 2048, 4096), (320, 320)), ((1, 3, 100, 100), (100, 100))]
rng = torch.Generator().manual_seed(1)
for _ in range(0 if len(sys.argv) > 1 else 40):
    ih, iw, oh, ow = (int(v) for v in torch.randint(1, 700, (4,), generator=rng))
    cases.append(((1, int(torch.randint(1, 4, (1,), generator=rng)), ih, iw), (oh, ow)))
with torch.inference_mode():
    for shape, size in cases:
        for dt in (torch.float32, torch.float16):
            x = torch.rand(shape, device=dev).to(dt)
            report(f"bl {shape}->{size} {dt}", tr.bilinear(x, size), F.interpolate(x, size, mode="bilinear",
                                                                                    align_corners=False))
            if tr.antialias_supported(x, size):
                report(f"aa {shape}->{size} {dt}", tr.antialias(x, size),
                       F.interpolate(x, size, mode="bilinear", align_corners=False, antialias=True))
            y = x * 3 - 1
            nm = tr.minmax(y, TINY)
            yf = y.float()
            lo, hi = yf.amin((1, 2, 3), keepdim=True), yf.amax((1, 2, 3), keepdim=True)
            ref = F.interpolate((yf - lo) / (hi - lo).clamp_min(TINY), size, mode="bilinear", align_corners=False)
            report(f"blnorm {shape}->{size} {dt}", tr.bilinear(y, size, norm=nm), ref)
    # u2net pre: x / amax -> (x - mean) / std -> fp16 channels-last
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    m_t = torch.tensor(mean, device=dev).view(1, 3, 1, 1)
    s_t = torch.tensor(std, device=dev).view(1, 3, 1, 1)
    for shape in ((1, 3, 1080, 1920), (2, 3, 480, 640)):
        img = torch.rand(shape, device=dev) * 0.8
        part = torch.empty((shape[0], tr.blocks((320, 320))), device=dev)
        xa = tr.antialias(img, (320, 320), part)
        got = tr.norm_cl(xa, part, TINY, mean, std)
        x = F.interpolate(img, (320, 320), mode="bilinear", align_corners=False, antialias=True)
        x = x / x.amax((1, 2, 3), keepdim=True).clamp_min(TINY)
        ref = ((x - m_t) / s_t).to(torch.float16).contiguous(memory_format=torch.channels_last)
        report(f"pre {shape}", got, ref)
        if got.stride() != ref.stride():
            print("STRIDE", got.stride(), ref.stride())
print("mismatches", bad, "cases", len(cases))


def t(fn, n=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n):
            fn()
    for _ in range(3):
        g.replay()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(10):
        g.replay()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / (10 * n) * 1e3


with torch.inference_mode():
    img = torch.rand((1, 3, 1080, 1920), device=dev)
    y16 = torch.rand((1, 1, 320, 320), device=dev).half()
    part = torch.empty((1, tr.blocks((320, 320))), device=dev)
    tr.antialias(img, (320, 320))

    def pre_torch():
        x = F.interpolate(img, (320, 320), mode="bilinear", align_corners=False, antialias=True)
        x = x / x.amax((1, 2, 3), keepdim=True).clamp_min(TINY)
        return ((x - m_t) / s_t).to(torch.float16).contiguous(memory_format=torch.channels_last)

    def post_torch():
        y = y16.float()
        lo, hi = y.amin((1, 2, 3), keepdim=True), y.amax((1, 2, 3), keepdim=True)
        y = (y - lo) / (hi - lo).clamp_min(TINY)
        return F.interpolate(y, (1080, 1920), mode="bilinear", align_corners=False)

    rows = {
        "aa torch": lambda: F.interpolate(img, (320, 320), mode="bilinear", align_corners=False, antialias=True),
        "aa ours": lambda: tr.antialias(img, (320, 320)),
        "aa ours+part": lambda: tr.antialias(img, (320, 320), part),
        "pre torch": pre_torch,
        "pre ours": lambda: tr.norm_cl(tr.antialias(img, (320, 320), part), part, TINY, mean, std),
        "bl torch f32": lambda: F.interpolate(y16.float(), (1080, 1920), mode="bilinear", align_corners=False),
        "bl ours f32": lambda: tr.bilinear(y16.float(), (1080, 1920)),
        "minmax": lambda: tr.minmax(y16, TINY),
        "post torch": post_torch,
        "post ours": lambda: tr.bilinear(y16, (1080, 1920), norm=tr.minmax(y16, TINY)),
    }
    for k, fn in rows.items():
        print(f"{k:14s} {t(fn):7.1f} us")
