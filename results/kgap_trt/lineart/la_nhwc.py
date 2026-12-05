"""lineart-anime U-Net: NCHW (current kernels path) vs channels-last with vol_norm instance norm + fused activations.
usage: la_nhwc.py [H W]"""
import statistics
import sys
import time
import warnings

import torch
import torch.nn.functional as F

import fastforks
from fastforks.kernels import vol_norm

warnings.filterwarnings("ignore")
h, w = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (512, 1024)
m = fastforks.load("lineart-anime", mode="kernels", device="cuda")
net = m._runner.net
ones = {}


def norm(x, conv_bias, slope):
    c = x.shape[1]
    if c not in ones:
        ones[c] = (torch.ones(c, device="cuda", dtype=torch.float16), torch.zeros(c, device="cuda", dtype=torch.float16))
    return vol_norm.norm_act_(x.unsqueeze(2), *ones[c], 1e-5, slope, conv_bias=conv_bias).squeeze(2)


def conv(mod, x, bias=True):
    return F.conv2d(x, mod.weight_cl, mod.bias if bias else None, 2, 1)


PHASE = "--phase" in sys.argv


def deconv(mod, x, bias=True):
    if not PHASE:
        return F.conv_transpose2d(x, mod.weight_cl, mod.bias if bias else None, 2, 1)
    # ConvTranspose2d(k4, s2, p1) as one 2x2 conv with the four output phases as channels, then a strided gather
    n, _, h, w = x.shape
    c = mod.weight.shape[1]
    y = F.conv2d(x, mod.w_phase, mod.b_phase if bias else None, 1, 1)  # [N, 4C, H+1, W+1] channels-last
    sn, _, sh, sw = y.stride()
    src = y.as_strided((n, h, 2, w, 2, c), (sn, sh, sh + 2 * c, sw, sw + c, 1), y.storage_offset())
    out = torch.empty((n, c, 2 * h, 2 * w), device=x.device, dtype=x.dtype, memory_format=torch.channels_last)
    out.permute(0, 2, 3, 1).view(n, h, 2, w, 2, c).copy_(src)
    return out


def block(b, xl):
    """Non-outermost block on its leaky input; returns relu(cat) (the parent's in-place uprelu applied)."""
    mods = list(b.model)
    if b.model[-1].__class__.__name__ == "InstanceNorm2d" and len(mods) == 5:  # innermost: leaky conv relu deconv norm
        d = conv(mods[1], xl).relu_()
        u = deconv(mods[3], d, bias=False)
        up = norm(u, mods[3].bias, 0.0)
    else:  # leaky conv norm sub relu deconv norm
        d = norm(conv(mods[1], xl, bias=False), mods[1].bias, 0.2)
        s = block(mods[3], d)
        u = deconv(mods[5], s, bias=False)
        up = norm(u, mods[5].bias, 0.0)
    c1 = xl.shape[1]
    out = torch.empty((xl.shape[0], c1 + up.shape[1], *xl.shape[2:]), device="cuda", dtype=xl.dtype,
                      memory_format=torch.channels_last)
    torch.clamp(xl, min=0, out=out[:, :c1])
    out[:, c1:].copy_(up)
    return out


def fwd(x):
    top = list(net.model.model)  # conv sub relu deconv tanh
    d = conv(top[0], x)
    d = F.leaky_relu_(d, 0.2)
    s = block(top[1], d)
    return torch.tanh(deconv(top[3], s))


for mod in net.modules():
    if isinstance(mod, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
        mod.weight_cl = mod.weight.contiguous(memory_format=torch.channels_last)
    if isinstance(mod, torch.nn.ConvTranspose2d):
        wt = mod.weight  # [Cin, Cout, 4, 4]
        cin, cout = wt.shape[:2]
        wp = torch.empty((2, 2, cout, cin, 2, 2), device=wt.device, dtype=wt.dtype)
        for a in range(2):
            for b in range(2):
                for r in range(2):
                    for s_ in range(2):
                        wp[a, b, :, :, r, s_] = wt[:, :, 3 - a - 2 * r, 3 - b - 2 * s_].t()
        mod.w_phase = wp.reshape(4 * cout, cin, 2, 2).contiguous(memory_format=torch.channels_last)
        mod.b_phase = None if mod.bias is None else mod.bias.repeat(4)


def med(f, n=5, rounds=3, warm=3):
    for _ in range(warm):
        f()
    rs = []
    for _ in range(rounds):
        ts = []
        for _ in range(n):
            torch.cuda.synchronize()
            t = time.perf_counter()
            f()
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        rs.append(statistics.median(ts))
    return statistics.median(rs) * 1e3


torch.manual_seed(0)
x = (torch.rand(1, 3, h, w, device="cuda") * 2 - 1).half()
xc = x.contiguous(memory_format=torch.channels_last)
with torch.inference_mode():
    ref = net(x).float()
    new = fwd(xc).float()
    d = (ref - new).abs()
    print(f"{h}x{w}: max |d| {d.max().item():.3e}, mean {d.mean().item():.3e}")
    for name, f in (("nchw", lambda: net(x)), ("nhwc+vol_norm", lambda: fwd(xc))):
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        t = med(f)
        print(f"  {name}: {t:.3f} ms, peak over resident {(torch.cuda.max_memory_allocated() - base) / 2**20:.0f} MiB")

if "--prof" in sys.argv:
    from collections import defaultdict

    from torch.profiler import ProfilerActivity, profile
    with torch.inference_mode(), profile(activities=[ProfilerActivity.CUDA]) as p:
        fwd(xc)
        torch.cuda.synchronize()
    agg = defaultdict(lambda: [0.0, 0])
    for e in p.events():
        if e.device_type.name == "CUDA":
            agg[e.name][0] += e.device_time_total / 1e3
            agg[e.name][1] += 1
    print(f"kernel sum {sum(v[0] for v in agg.values()):.3f} ms, {sum(v[1] for v in agg.values())} launches")
    for k, (ms, c) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:22]:
        print(f"  {ms:7.3f} {c:4d}x {k[:140]}")
