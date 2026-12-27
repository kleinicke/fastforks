"""Byte inputs and normalized RGB must give identical levels before model-specific normalization."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from fastforks._core.preprocess import resize_levels, resize_library


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("cubic", [False, True])
@pytest.mark.parametrize("size", [(17, 29), (12, 8), (31, 57), (9, 47)])
def test_resize_levels(device: str, *, cubic: bool, size: tuple[int, int]) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    # Keep the strided layout of an interleaved image with the alpha channel removed.
    values = torch.randint(256, (2, 17, 29, 4), dtype=torch.uint8, generator=torch.Generator().manual_seed(7))
    pixels = values.to(device).permute(0, 3, 1, 2)[:, :3]
    normalized = pixels.float() / 255
    mode = "bicubic" if cubic else "bilinear"
    for image in (pixels, normalized, normalized * 0.75):
        levels = (image.float() * 255).round() if image.is_floating_point() else pixels.float()
        source = levels.byte() if device == "cpu" else levels
        reference = F.interpolate(source, size, mode=mode, antialias=True, align_corners=False)
        expected = reference.float().round().clamp(0, 255)
        torch.testing.assert_close(resize_levels(image, size, cubic=cubic), expected, atol=0, rtol=0)


@pytest.mark.parametrize(("mode", "device"), [("kernels", "cpu"), ("kernels", "mps"), ("portable", "cuda")])
def test_the_cuda_resize_is_for_cuda_kernels_only(mode: str, device: str) -> None:
    """MLX kernels report a `cpu` host device and take NumPy images: they must not get the uint8 CUDA path."""
    card = SimpleNamespace(kernel_libs_on=lambda _device: ("torch_resize",))
    model = SimpleNamespace(backend=SimpleNamespace(mode=mode), device=torch.device(device), card=card)
    assert resize_library(model) is None
