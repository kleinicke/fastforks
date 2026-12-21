"""LOG 209: per-kernel GPU durations (torch.profiler, CUPTI) of the trunk's fs dwconv7 + ln_gather_h vs dw7_ln configs."""
import torch
from torch.profiler import ProfilerActivity, profile

from fastforks._optimize import conv_ops
from fastforks.kernels import dw_conv, fs, fvm_seg
from fastforks.shared.convnext_trunk import Trunk

dev = torch.device("cuda")
mod = dw_conv.load(dev)
tr = Trunk.__new__(Trunk)
tr.ops, tr.fs, tr.seg = conv_ops, fs.load(dev), fvm_seg.load(dev)
tr._idx, tr._old, tr.eps = torch.arange(1 << 20, dtype=torch.int32, device=dev), [], 1e-6
g = torch.Generator(device=dev).manual_seed(0)
for c, s, cfgs in ((384, 14, [(1, 4), (4, 8)]), (96, 56, [(2, 8), (4, 32)]), (1536, 7, [(1, 2)]), (256, 28, [(1, 4)])):
    x = torch.randn(1, c, s, s, generator=g, device=dev).half().contiguous(memory_format=torch.channels_last)
    w = (torch.randn(c, 1, 7, 7, generator=g, device=dev) * 0.1).half()
    b = (torch.randn(c, generator=g, device=dev) * 0.1).half()
    lw, lb = torch.ones(c, device=dev).half(), torch.zeros(c, device=dev).half()
    rsc = w[:, 0].permute(1, 2, 0).contiguous()
    dwf, dbf = rsc.reshape(49, -1).float().contiguous(), b.float()
    y = torch.empty(1, s, s, c, dtype=torch.half, device=dev)
    fns = {"trunk": lambda: tr._ln(tr._dw(x, rsc, b, dwf, dbf).permute(0, 2, 3, 1), (lw, lb))}
    for tx, r in cfgs:
        fns[f"t{tx}r{r}"] = lambda tx=tx, r=r: mod.launch(f"dw7_ln_c{c}_t{tx}", (-(-(s * -(-s // tx)) // r), 1, 1), (c // 8, r, 1), x, c, rsc, b, lw, lb, 1e-6, y, s, s)
    for k, fn in fns.items():
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            for _ in range(20):
                fn()
            torch.cuda.synchronize()
        ev = [e for e in p.events() if e.device_type.name == "CUDA"]
        per = {}
        for e in ev:
            per.setdefault(e.name[:40], []).append(e.device_time)
        print(c, s, k, {n: round(sorted(v)[len(v) // 2], 2) for n, v in per.items()}, flush=True)
