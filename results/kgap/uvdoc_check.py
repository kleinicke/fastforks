"""UVDoc kernels (graph and eager) vs portable fp16: unwarped image diffs on smooth random photos.

python results/kgap/uvdoc_check.py
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from fastforks import restoration


def main() -> None:
    """Print max / mean |kernels - portable| per size and option."""
    torch.manual_seed(0)
    p = restoration.load("uvdoc", mode="portable", device="cuda")
    ks = {g: restoration.load("uvdoc", mode="kernels", device="cuda", cuda_graphs=g) for g in (True, False)}
    for b, h, w in ((1, 512, 512), (2, 712, 488), (1, 1200, 900)):
        img = F.interpolate(torch.rand(b, 3, h // 16, w // 16, device="cuda"), (h, w), mode="bilinear").clamp(0, 1)
        with torch.inference_mode():
            ref = p(img).image.float()
            for g, k in ks.items():
                for _ in range(3):  # eager, capture, replay
                    out = k(img).image.float()
                d = (out - ref).abs()
                print(f"graphs {g} {b}x{h}x{w}: max {d.max():.5f} mean {d.mean():.6f}")


if __name__ == "__main__":
    main()
