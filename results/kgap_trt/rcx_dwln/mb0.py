"""recover-cx 7x7 dwconv + LN: recover_motion.dwln7 (tiles 8 / 16 / 32) vs dw_conv.dw7_layer_norm on the shapes of one
1080x1920 call: time (median of 9 after 3 warm-ups), bit-equality, error vs fp32 torch. usage: mb0.py REF H W"""
import statistics
import sys
import warnings

import torch
import torch.nn.functional as F

import fastforks
from fastforks.kernels import dw_conv, recover_motion

warnings.filterwarnings("ignore")
ref, h, w = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
m = fastforks.load(ref, mode="kernels", device="cuda")
cap = {}
orig = recover_motion.dwconv7_layer_norm


def hook(x, weight, bias, norm, tile=None):
    key = tuple(x.shape)
    cap.setdefault(key, [x.clone(), weight, bias, norm, 0])[4] += 1
    return orig(x, weight, bias, norm, tile)


def timed(fn, n=9):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)


recover_motion.dwconv7_layer_norm = hook
g = torch.Generator(device="cuda").manual_seed(0)
i0 = (torch.rand((1, 3, h, w), device="cuda", generator=g) * 255).to(torch.uint8)
i1 = torch.roll(i0, 3, -1)
with torch.inference_mode():
    m(i0, i1)
    recover_motion.dwconv7_layer_norm = orig
    tot = {}
    for key, (x, taps, bias, norm, calls) in cap.items():
        c = key[1]
        w16 = taps.view(7, 7, c).half().contiguous()
        r = F.conv2d(x.float(), taps.t().reshape(c, 1, 7, 7), bias.float(), padding=3, groups=c)
        r = F.layer_norm(r.half().float().permute(0, 2, 3, 1), (c,), norm.weight.float(), norm.bias.float(), norm.eps)
        base = orig(x, taps, bias, norm)
        line = [f"{key} x{calls}"]
        for t in (8, 16, 32):
            ms = timed(lambda t=t: orig(x, taps, bias, norm, t))
            tot[t] = tot.get(t, 0) + ms * calls
            line.append(f"dwln7_{t} {ms * 1e3:.1f} us")
        if c in dw_conv.LN_CHANNELS:
            y = dw_conv.dw7_layer_norm(x, w16, bias, norm.weight, norm.bias, norm.eps)
            ms = timed(lambda: dw_conv.dw7_layer_norm(x, w16, bias, norm.weight, norm.bias, norm.eps))
            tot["dw"] = tot.get("dw", 0) + ms * calls
            d = (y.float() - r).abs()
            line.append(f"dw_conv {ms * 1e3:.1f} us eq {(y == base).float().mean().item():.4f} err max {d.max().item():.3g}"
                        f" mean {d.mean().item():.3g}")
        d = (base.float() - r).abs()
        line.append(f"| current err max {d.max().item():.3g} mean {d.mean().item():.3g}")
        print("  ".join(line))
    print("total ms:", {k: round(v, 3) for k, v in tot.items()})
