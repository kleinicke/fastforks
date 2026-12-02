"""TEED kernels vs portable fp16: output diffs (soft map and safe_steps=2), the bilinear kernel vs F.interpolate.

python results/kgap/teed_check.py
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from fastforks import edges
from fastforks.kernels import smish


def main() -> None:
    """Print max / mean |kernels - portable| per size and option."""
    torch.manual_seed(0)
    for steps in (0, 2):
        p = edges.load("teed", mode="portable", device="cuda", safe_steps=steps)
        k = edges.load("teed", mode="kernels", device="cuda", safe_steps=steps)
        for b, h, w in ((1, 1080, 1920), (2, 512, 512), (3, 600, 800), (1, 300, 420)):
            img = torch.rand(b, 3, h // 8, w // 8, device="cuda")
            img = F.interpolate(img, (h, w), mode="bilinear").clamp(0, 1)
            with torch.inference_mode():
                ref = p(img).edges.float()
                for _ in range(3):  # eager, capture, replay
                    out = k(img).edges.float()
            d = (out - ref).abs()
            print(
                f"steps {steps} {b}x{h}x{w}: max {d.max():.5f} mean {d.mean():.6f} "
                f"p99 {d.flatten().float().quantile(0.99) if d.numel() < 2**24 else float('nan'):.5f}"
            )
    from fastforks.shared.teed.net.Fsmish import smish as fsmish  # noqa: PLC0415

    allh = torch.arange(-(2**15), 2**15, dtype=torch.int32, device="cuda").to(torch.int16).view(torch.float16)
    ref, out = fsmish(allh), smish.Activation(allh.device)(allh)
    same = (ref == out) | (ref.isnan() & out.isnan())
    print(f"smish over all fp16: {(~same).sum().item()} mismatches")
    x = torch.rand(3, 128, 224, device="cuda")
    for size in ((1080, 1920), (128, 224), (200, 100), (64, 64)):
        a = F.interpolate(x[:, None], size, mode="bilinear", align_corners=False)[:, 0]
        print("bilinear", size, f"max {(smish.bilinear(x, *size) - a).abs().max():.3g}")


if __name__ == "__main__":
    main()
