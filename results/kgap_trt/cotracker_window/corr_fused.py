import json, sys, torch
from fastforks.kernels import cotracker_corr, cotracker_window as cw_mod

torch.manual_seed(0)
dev = torch.device("cuda")

def med(fn, reps=20):
    for _ in range(3): fn()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
    return sorted(ts)[len(ts) // 2]

for (n, s, h, w) in [(136, 60, 120, 214), (136, 60, 15, 26), (8192 // 24, 24, 120, 214), (5, 7, 9, 11)]:
    feat = torch.randn(s, h, w, 128, device=dev).half()
    frames = torch.arange(s, device=dev).expand(n, s)
    coords = torch.rand(n, s, 2, device=dev) * torch.tensor([w + 6, h + 6], device=dev) - 3
    qf = torch.randint(0, s, (n,), device=dev)
    sup = cotracker_corr.support(feat, qf, coords[:, 0])
    buf = torch.zeros(n * s, 2408, device=dev, dtype=torch.half)
    buf2 = torch.zeros_like(buf)

    def old():
        g, fr = cw_mod.window(feat, frames, coords)
        c = torch.matmul(g.view(n, s * 64, -1), sup).view(n, s, 8, 8, 49)
        cotracker_corr.interpolate(c, fr, out=buf[:, :2401].view(n, s, 7, 7, 49))
        return g, c

    def new():
        assert cw_mod.correlate(feat, frames, coords, sup, buf2)

    g, c = old(); new(); torch.cuda.synchronize()
    exact64 = (g.view(n, s * 64, -1).double() @ sup.double()).half().view_as(c)
    exact32 = (g.view(n, s * 64, -1).float() @ sup.float()).half().view_as(c)
    d = (buf.float() - buf2.float()).abs()
    rel = d / buf.float().abs().clamp_min(1e-3)
    r = dict(n=n, s=s, h=h, w=w,
             magma_eq_f64=(c == exact64).float().mean().item(), magma_eq_f32=(c == exact32).float().mean().item(),
             fused_eq=(buf == buf2).float().mean().item(), max_abs=d.max().item(), max_rel=rel.max().item(),
             pad_zero=bool((buf2[:, 2401:] == 0).all()),
             old_ms=med(old), new_ms=med(new))
    print(json.dumps(r), flush=True)
