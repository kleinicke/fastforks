"""nnfoundation-vit kernels: stream=True (blocks staged from the host) gives the resident run's features exactly."""
import numpy as np
import torch

from fastforks import volume

x = np.random.default_rng(0).normal(size=(192, 192, 192)).astype(np.float32)
with torch.inference_mode():
    a = volume.load("nnfoundation-vit", mode="kernels", device="cuda")(x).features[0].float()
    b = volume.load("nnfoundation-vit", mode="kernels", device="cuda", stream=True)(x).features[0].float()
print(f"stream vs resident: max abs diff {(a - b).abs().max().item():.3e}, equal {torch.equal(a, b)}")
