"""Mean / p99 / max |kernels - portable float32| over DIV2K validation LR images 0801-0820 (real-image analog of
the golden metric). usage: div2k_err.py REF SCALE"""
import sys

import cv2
import torch

import fastforks

ref, s = sys.argv[1], int(sys.argv[2])
root = "/home/florian/projects/data/restoration/div2k/DIV2K_valid_LR_bicubic"
k = fastforks.load(ref, mode="kernels", device="cuda")
p = fastforks.load(ref, mode="portable", device="cuda", dtype="float32")
means, p99s, mx = [], [], 0.0
with torch.inference_mode():
    for i in range(801, 821):
        im = cv2.imread(f"{root}/X{s}/{i:04d}x{s}.png")[:, :, ::-1].copy()
        x = torch.from_numpy(im).cuda().permute(2, 0, 1).float()[None] / 255
        e = (k(x).image.float() - p(x).image.float()).abs().flatten()
        means.append(float(e.mean()))
        p99s.append(float(e.kthvalue(int(0.99 * e.numel())).values))
        mx = max(mx, float(e.max()))
print(f"{ref} DIV2K 0801-0820 kernels vs portable32: mean {sum(means) / len(means):.6f} p99 {sum(p99s) / len(p99s):.5f} max {mx:.4f}")
