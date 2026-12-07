"""LOG 209 microbench: ConvNeXt block front (7 x 7 depthwise conv + LayerNorm) per width.
before = fvm_conv dwconv (`ops.dwconv`, the kernels path) + F.layer_norm; dw = dw_conv.dwconv + F.layer_norm;
fused = dw_conv.dw7_layer_norm. us per call: median of 5 rounds x 50 calls (CUDA events). Errors vs an fp32 conv + LN."""
import statistics
import subprocess

import torch
import torch.nn.functional as F

from fastforks._optimize import ops
from fastforks.kernels import dw_conv

dev = torch.device("cuda")
dw_conv.load(dev)
commit = subprocess.run(["git", "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True).stdout.strip()
print(f"# {commit} + uncommitted, {torch.cuda.get_device_name()}, torch {torch.__version__}")


def bench(fn):
    for _ in range(10):
        fn()
    meds = []
    for _ in range(5):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(50):
            fn()
        b.record()
        torch.cuda.synchronize()
        meds.append(a.elapsed_time(b) / 50 * 1e3)
    return statistics.median(meds)


g = torch.Generator(device=dev).manual_seed(0)
print("model | N C H W | before us | dw us | fused us | fused err max / mean | before err max / mean | fused vs before max")
for name, shapes in (
    ("base-448", [(128, 112), (256, 56), (512, 28), (1024, 14)]),
    ("tiny-224", [(96, 56), (192, 28), (384, 14), (768, 7)]),
    ("large-384", [(192, 96), (384, 48), (768, 24), (1536, 12)]),
):
    for c, s in shapes:
        x = torch.randn(1, c, s, s, generator=g, device=dev).half().contiguous(memory_format=torch.channels_last)
        w = (torch.randn(c, 1, 7, 7, generator=g, device=dev) * 0.1).half()
        b = (torch.randn(c, generator=g, device=dev) * 0.1).half()
        lw = (1 + 0.1 * torch.randn(c, generator=g, device=dev)).half()
        lb = (0.1 * torch.randn(c, generator=g, device=dev)).half()
        rsc = w[:, 0].permute(1, 2, 0).contiguous()
        eps = 1e-6

        def before():
            h = ops.dwconv(x, rsc, b, [1, 1], [3, 3], 0).permute(0, 2, 3, 1)
            return F.layer_norm(h, (c,), lw, lb, eps)

        def dw():
            h = dw_conv.dwconv(x, rsc, b, (1, 1), (3, 3)).permute(0, 2, 3, 1)
            return F.layer_norm(h, (c,), lw, lb, eps)

        def fused():
            return dw_conv.dw7_layer_norm(x, rsc, b, lw, lb, eps)

        ref = F.layer_norm(F.conv2d(x.float(), w.float(), b.float(), 1, 3, 1, c).permute(0, 2, 3, 1), (c,), lw.float(), lb.float(), eps)
        yb, yd, yf = before().float(), dw().float(), fused().float()
        assert torch.equal(ops.dwconv(x, rsc, b, [1, 1], [3, 3], 0), dw_conv.dwconv(x, rsc, b, (1, 1), (3, 3))), "dwconv bits"
        ef, eb = (yf - ref).abs(), (yb - ref).abs()
        tb, td, tf = bench(before), bench(dw), bench(fused)
        print(f"{name} | 1 {c} {s} {s} | {tb:.1f} | {td:.1f} | {tf:.1f} | {ef.max():.2e} / {ef.mean():.2e} | "
              f"{eb.max():.2e} / {eb.mean():.2e} | {(yf - yb).abs().max():.2e}", flush=True)
