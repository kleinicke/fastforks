import torch
from fastforks.kernels import cfnet_volume, cascade_volume
torch.manual_seed(0)
def feats(b, cg, cc, h, w):
    f = lambda c: (torch.randn(b, c, h, w, device="cuda") * 2).half().contiguous(memory_format=torch.channels_last) if c else None
    return (f(cg), f(cg), f(cc), f(cc))
cases = [
    (1, 320, 12, 40, 136, 240, torch.arange(12., device="cuda").view(1, 12, 1, 1) * 4),
    (1, 160, 6, 20, 272, 480, None),
    (2, 64, 5, 8, 17, 29, None),
    (2, 0, 7, 0, 17, 29, None),
    (1, 128, 3, 16, 9, 11, None),
]
for b, cg, cc, g, h, w, s in cases:
    fs = feats(b, cg, cc, h, w)
    if s is None:  # local hypotheses around a smooth disparity, as in the second stage
        yy, xx = torch.meshgrid(torch.arange(h, device="cuda"), torch.arange(w, device="cuda"), indexing="ij")
        base = (w / 8) * (1 + torch.sin(xx / 37.0) * torch.cos(yy / 23.0))
        s = (base + torch.arange(12, device="cuda").view(12, 1, 1) - 5.5).expand(b, 12, h, w).contiguous()
    ref = cfnet_volume.cascade(fs, s, g, 0.37)
    got = cascade_volume.cascade(fs, s, g, 0.37)
    eq = torch.equal(ref.view(torch.int16), got.view(torch.int16)) and ref.stride() == got.stride()
    diff = (ref.float() - got.float()).abs().max().item()
    times = []
    for fn in (cfnet_volume.cascade, cascade_volume.cascade):
        for _ in range(3): fn(fs, s, g, 0.37)
        ts = []
        for _ in range(7):
            a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); fn(fs, s, g, 0.37); e.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(e))
        times.append(sorted(ts)[3])
    out = torch.empty_like(ref); z = []
    for _ in range(7):
        a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); out.zero_(); e.record(); torch.cuda.synchronize(); z.append(a.elapsed_time(e))
    print(f"zero_ {sorted(z)[3]:.3f} ms")
    print(f"b{b} cg{cg} cc{cc} g{g} {h}x{w}: bit_equal={eq} maxdiff={diff:.3g} old={times[0]:.3f} new={times[1]:.3f} ms", flush=True)
