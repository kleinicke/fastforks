import torch
from fastforks.kernels import cotracker_corr, cotracker_window
g = torch.Generator(device="cuda").manual_seed(0)
for (t, h, w, c, n, s) in [(24, 120, 213, 128, 292, 24), (24, 15, 26, 128, 292, 24), (3, 9, 11, 16, 5, 3)]:
    feat = torch.randn(t, h, w, c, device="cuda", generator=g).half()
    frames = torch.arange(s, device="cuda").expand(n, s)
    coords = torch.rand(n, s, 2, device="cuda", generator=g) * torch.tensor([w + 8, h + 8], device="cuda") - 4
    a, fa = cotracker_corr.window(feat, frames, coords)
    b, fb = cotracker_window.window(feat, frames, coords)
    ok = torch.equal(a, b) and torch.equal(fa, fb)
    ts = []
    for fn in (cotracker_corr.window, cotracker_window.window):
        for _ in range(3): fn(feat, frames, coords)
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        for _ in range(20): fn(feat, frames, coords)
        e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) / 20)
    print((t, h, w, c, n, s), "equal", ok, "old %.3f new %.3f ms" % tuple(ts))
