"""Microbench of flowseek-t's refine-block front (LOG 200): 7x7 depthwise conv (768 ch) + bias + LayerNorm, fp16
channels-last [B, 768, h, w]. Variants: cudnn (the Kernels path: nn.Conv2d + F.layer_norm), dw (dw_conv k7 + bias in
fp32, then F.layer_norm), fused (dw_conv.dw7_layer_norm). Error vs an fp32 reference (mean / max |d|).
usage: mb.py h w [batch]"""
import statistics
import sys

import torch
import torch.nn.functional as F

from fastforks.kernels import dw_conv

h, w = int(sys.argv[1]), int(sys.argv[2])
B = int(sys.argv[3]) if len(sys.argv) > 3 else 1
C = 768
dev = torch.device("cuda")
torch.manual_seed(0)
x = torch.randn(B, C, h, w, device=dev).half().contiguous(memory_format=torch.channels_last)
conv = torch.nn.Conv2d(C, C, 7, padding=3, groups=C).to(dev)
lnw, lnb = torch.rand(C, device=dev) + 0.5, torch.randn(C, device=dev) * 0.1
convh = torch.nn.Conv2d(C, C, 7, padding=3, groups=C).to(dev).half().to(memory_format=torch.channels_last)
convh.load_state_dict({k: v.half() for k, v in conv.state_dict().items()})
w_rsc = convh.weight[:, 0].permute(1, 2, 0).contiguous()  # [7, 7, C] fp16
w_tap = conv.weight[:, 0].permute(1, 2, 0).reshape(49, C).float().contiguous()  # fp32 [49][C]
b32, g32, be32 = conv.bias.float().contiguous(), lnw.half().float(), lnb.half().float()
lnwh, lnbh = lnw.half(), lnb.half()


def ref():
    y = F.conv2d(x.float(), convh.weight.float(), convh.bias.float(), padding=3, groups=C)
    return F.layer_norm(y.permute(0, 2, 3, 1), (C,), g32, be32, 1e-6)


def v_cudnn():
    return F.layer_norm(convh(x).permute(0, 2, 3, 1), (C,), lnwh, lnbh, 1e-6)


def v_dw():
    return F.layer_norm(dw_conv.dwconv(x, w_rsc, convh.bias, (1, 1), (3, 3)).permute(0, 2, 3, 1), (C,), lnwh, lnbh, 1e-6)


def v_fused():
    return dw_conv.dw7_layer_norm(x, w_rsc, convh.bias, lnwh, lnbh, 1e-6)


def bench(f, n=50):
    for _ in range(5):
        f()
    meds = []
    for _ in range(3):
        ts = []
        for _ in range(n):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            f()
            b.record()
            b.synchronize()
            ts.append(a.elapsed_time(b))
        meds.append(statistics.median(ts))
    return statistics.median(meds)


with torch.inference_mode():
    r = ref()
    for name, f in [("cudnn", v_cudnn), ("dw", v_dw), ("fused", v_fused)]:
        o = f().float()
        d = (o - r).abs()
        print(f"{B}x{C}x{h}x{w} {name}: {bench(f):.4f} ms  err mean {d.mean().item():.3e} max {d.max().item():.3e}", flush=True)
    d = (v_fused().float() - v_dw().float()).abs()
    print(f"fused vs dw + F.layer_norm: max |d| {d.max().item():.3e}, unequal {(d > 0).float().mean().item():.2%}")
