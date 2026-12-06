"""isnet pre / post on torch_resize vs torch: bit-equality over random sizes, then GPU time (CUDA-graph replays) at
1080 x 1920 (network side 1024). usage: probe.py"""
import torch
import torch.nn.functional as F

from fastforks.kernels import torch_resize as tr

dev, TINY, bad = "cuda", 1e-8, 0
mean, std = (0.5, 0.5, 0.5), (1.0, 1.0, 1.0)
m_t = torch.tensor(mean, device=dev).view(1, 3, 1, 1)
s_t = torch.tensor(std, device=dev).view(1, 3, 1, 1)


def bits(a):
    return a.view(torch.int32 if a.dtype == torch.float32 else torch.int16)


def report(name, a, b):
    global bad
    if a.shape != b.shape or a.dtype != b.dtype or a.stride() != b.stride() or not torch.equal(bits(a), bits(b)):
        bad += 1
        print("MISMATCH", name, a.shape, b.shape, a.stride(), b.stride(), (a.float() - b.float()).abs().max().item())


def pre_torch(img, s, mm=m_t, ss=s_t):
    x = F.interpolate(img, (s, s), mode="bilinear", align_corners=False)
    return ((x - mm) / ss).to(torch.float16).contiguous(memory_format=torch.channels_last)


def post_torch(y, size):
    y = F.interpolate(y.float(), size, mode="bilinear", align_corners=False)[:, 0]
    lo, hi = y.amin((1, 2), keepdim=True), y.amax((1, 2), keepdim=True)
    return (y - lo) / (hi - lo).clamp_min(TINY)


rng = torch.Generator().manual_seed(2)
cases = [((1, 1080, 1920), 1024), ((2, 480, 640), 1024), ((1, 1024, 1024), 1024), ((1, 37, 91), 64), ((3, 700, 300), 320)]
for _ in range(40):
    b, h, w, s = (int(v) for v in torch.randint(1, 900, (4,), generator=rng))
    cases.append(((b % 3 + 1, h, w), s))
with torch.inference_mode():
    for (b, h, w), s in cases:
        img = torch.rand((b, 3, h, w), device=dev)
        mm = torch.rand(3).tolist()
        sd = (torch.rand(3) + 0.2).tolist()
        report(f"pre {b, h, w} {s}", tr.bilinear_cl(img, (s, s), mm, sd),
               pre_torch(img, s, torch.tensor(mm, device=dev).view(1, 3, 1, 1), torch.tensor(sd, device=dev).view(1, 3, 1, 1)))
        for dt in (torch.float16, torch.float32):
            y = (torch.rand((b, 1, s, s), device=dev) * 3 - 1).to(dt)
            report(f"post {b, h, w} {s} {dt}", tr.bilinear_minmax(y, (h, w), TINY)[:, 0], post_torch(y, (h, w)))
        yc = torch.full((b, 1, s, s), 0.25, device=dev, dtype=torch.float16)  # constant map: den = tiny
        report(f"post const {b, h, w}", tr.bilinear_minmax(yc, (h, w), TINY)[:, 0], post_torch(yc, (h, w)))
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
    y16 = torch.rand((1, 1, 1024, 1024), device=dev).half()
    rows = {
        "pre torch": lambda: pre_torch(img, 1024),
        "pre ours": lambda: tr.bilinear_cl(img, (1024, 1024), mean, std),
        "post torch": lambda: post_torch(y16, (1080, 1920)),
        "post ours": lambda: tr.bilinear_minmax(y16, (1080, 1920), TINY),
    }
    for k, fn in rows.items():
        print(f"{k:12s} {min(t(fn) for _ in range(3)):7.1f} us")
