"""Pixel-decoder FPN tail at OneFormer 1080p (1/4 level 160x288, C=256, Swin stage-1 192 ch, encoder top 80x144), fp16,
cuDNN: A = current (channels_last conv weights, native GroupNorm -> NCHW clone + conv CL clones), B = NCHW conv weights,
C = CL weights + CL GroupNorm (group_silu.group_stats + fp32 addcmul into an fp16 CL out, relu_). Median of 3 x median
of 20 (CUDA events), max |d| vs A. usage: mb0.py"""
import statistics
import subprocess
import time

import torch
import torch.nn.functional as F
from torch import nn

from fastforks.kernels import group_silu

torch.manual_seed(0)
dev = torch.device("cuda")
torch.backends.cudnn.benchmark = True
H, W, C, C1 = 160, 288, 256, 192
feats = torch.randn(1, C1, H, W, device=dev).half()
top = torch.randn(1, H // 2 * W // 2, C, device=dev).half().transpose(1, 2).view(1, C, H // 2, W // 2)


def mods(cl):
    lat = nn.Sequential(nn.Conv2d(C1, C, 1, bias=False), nn.GroupNorm(32, C))
    outc = nn.Sequential(nn.Conv2d(C, C, 3, padding=1, bias=False), nn.GroupNorm(32, C), nn.ReLU())
    proj = nn.Conv2d(C, C, 1)
    for m in (lat, outc, proj):
        for p in m.parameters():
            p.data.normal_(0, 0.05)
    ms = [m.to(dev).half() for m in (lat, outc, proj)]
    if cl:
        for m in ms:
            m.to(memory_format=torch.channels_last)
    return ms


def gn_cl(gn, x, relu):
    n, c = x.shape[:2]
    st = group_silu.group_stats(x, gn.num_groups, gn.eps).view(n, gn.num_groups, 1, 2)
    a = (st[..., 1] * gn.weight.float().view(gn.num_groups, -1)).view(n, c, 1, 1)
    b = gn.bias.float().view(n * 0 + 1, c, 1, 1) - st[..., 0].expand(n, gn.num_groups, c // gn.num_groups).reshape(n, c, 1, 1) * a
    out = torch.empty_like(x, memory_format=torch.channels_last)
    torch.addcmul(b, x, a, out=out)
    return out.relu_() if relu else out


def run(ms, cl_gn):
    lat, outc, proj = ms
    if cl_gn:
        f = gn_cl(lat[1], lat[0](feats), False)
    else:
        f = lat(feats)
    y = f + F.interpolate(top, size=f.shape[-2:], mode="bilinear", align_corners=False)
    y = gn_cl(outc[1], outc[0](y), True) if cl_gn else outc(y)
    return proj(y)


def t(fn):
    for _ in range(5):
        fn()
    meds = []
    for _ in range(3):
        ts = []
        for _ in range(20):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
        meds.append(statistics.median(ts))
    return statistics.median(meds)


commit = subprocess.run(["git", "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True).stdout.strip()
print(f"## mb0 {commit} {torch.cuda.get_device_name()} {time.strftime('%F %T')}")
with torch.inference_mode():
    ma = mods(True)
    mb = mods(False)
    for x, y in zip(ma, mb):
        y.load_state_dict(x.state_dict())
    ref = run(ma, False).float()
    for name, ms, clg in (("A current CL+native GN", ma, False), ("B NCHW weights", mb, False), ("C CL + CL GN", ma, True)):
        o = run(ms, clg)
        print(f"{name}: {t(lambda: run(ms, clg)):.3f} ms  max|d| {(o.float() - ref).abs().max().item():.4g}  "
              f"out CL {o.is_contiguous(memory_format=torch.channels_last)}", flush=True)
    for name, ms in (("GN only native (NCHW clone)", ma), ):
        x = ma[0][0](feats)
        print(f"lat conv out CL {x.is_contiguous(memory_format=torch.channels_last)}; native GN {t(lambda: ma[0][1](x)):.3f} ms; "
              f"CL GN {t(lambda: gn_cl(ma[0][1], x, True)):.3f} ms; stats only {t(lambda: group_silu.group_stats(x, 32, 1e-5)):.3f} ms")
