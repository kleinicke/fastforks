"""fvm conv_fused tile configs on the ppocrv5-mobile detector's slow conv shapes (fp16, CUDA events, 20 calls)."""
import torch

from fastforks._optimize import conv_ops
from fastforks.kernels import fvm_conv

dev = torch.device("cuda")
fvm_conv.load(dev)
cl = torch.channels_last
shapes = {  # name: (C, H, W, K, k, stride)
    "b0.0 pw 16->32": (16, 544, 960, 32, 1, 1),
    "b1.0 pw 32->48": (32, 272, 480, 48, 1, 1),
    "b1.1 pw 48->48": (48, 272, 480, 48, 1, 1),
    "inp0 96->24 3x3": (96, 272, 480, 24, 3, 1),
    "head conv2 24->96": (24, 272, 480, 96, 1, 1),
    "ins0 48->96": (48, 272, 480, 96, 1, 1),
}


def us(f, n=20):
    for _ in range(3):
        f()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n):
        f()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / n * 1e3


torch.manual_seed(0)
with torch.inference_mode():
    for name, (c, h, w, k, r, s) in shapes.items():
        x = torch.randn(1, c, h, w, device=dev).half().contiguous(memory_format=cl)
        wt = (torch.randn(k, c, r, r, device=dev) * 0.1).half().contiguous(memory_format=cl)
        bias = torch.randn(k, device=dev).half()
        p = r // 2
        ref = conv_ops.conv_fused(x, wt, bias, None, (p, p), (s, s), 4)
        row = [f"{name:20s} auto {us(lambda: conv_ops.conv_fused(x, wt, bias, None, (p, p), (s, s), 4)):7.1f}"]
        for cfg in range(12):
            try:
                y = conv_ops.conv_fused(x, wt, bias, None, (p, p), (s, s), 4, cfg)
                d = (y.float() - ref.float()).abs().max().item()
                row.append(f"c{cfg} {us(lambda: conv_ops.conv_fused(x, wt, bias, None, (p, p), (s, s), 4, cfg)):6.1f}{'' if d == 0 else f'(d{d:.2g})'}")
            except Exception:  # noqa: BLE001
                pass
        print(" ".join(row), flush=True)
