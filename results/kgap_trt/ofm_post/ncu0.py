"""one mask_up launch at the OneFormer 1080 x 1920 sizes (random masks), for ncu."""
import torch

from fastforks.kernels import mask_up

g = torch.Generator(device="cuda").manual_seed(0)
x = torch.randn((1, 250, 160, 288), device="cuda", generator=g, dtype=torch.float16) * 6
out = torch.empty((1, 250, 139, 1920), device="cuda", dtype=torch.float16)
for _ in range(2):
    mask_up.sigmoid_rows(x, (640, 1152), (640, 1138), (1080, 1920), 139, out)
torch.cuda.synchronize()
