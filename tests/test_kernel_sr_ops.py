"""Compare the super-resolution fused operations with their PyTorch fp16 evaluation order."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from fastforks.kernels import sr_ops

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("learned", [False, True])
def test_channel_slice_activation(*, learned: bool) -> None:
    g = torch.Generator(device="cuda").manual_seed(2201)
    storage = torch.randn(2, 48, 11, 13, device="cuda", dtype=torch.float16, generator=g).to(
        memory_format=torch.channels_last
    )
    original = storage.clone()
    x = storage[:, 16:35]
    bias = torch.randn(19, device="cuda", dtype=x.dtype, generator=g)
    slope = torch.randn(19, device="cuda", dtype=x.dtype, generator=g) if learned else None
    value = x + bias[None, :, None, None]
    expected = F.prelu(value, slope) if slope is not None else F.leaky_relu(value, 0.2)
    got = sr_ops.bias_activation(x, bias, slope)
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
    torch.testing.assert_close(storage[:, :16], original[:, :16], rtol=0, atol=0)
    torch.testing.assert_close(storage[:, 35:], original[:, 35:], rtol=0, atol=0)


@pytest.mark.parametrize("attention", [False, True])
def test_residual(*, attention: bool) -> None:
    g = torch.Generator(device="cuda").manual_seed(40)
    branch = torch.randn(2, 19, 7, 11, device="cuda", dtype=torch.float16, generator=g).to(
        memory_format=torch.channels_last
    )
    skip = torch.randn_like(branch)
    expected = (branch + skip) * (branch.sigmoid() - 0.5) if attention else branch * 0.2 + skip
    torch.testing.assert_close(sr_ops.residual(branch, skip, attention=attention), expected, rtol=0, atol=0)


@pytest.mark.parametrize("scale", [2, 4])
def test_packed_shuffle_residual(scale: int) -> None:
    g = torch.Generator(device="cuda").manual_seed(23)
    low = torch.randn(2, 3 * scale**2, 9, 7, device="cuda", dtype=torch.float16, generator=g).to(
        memory_format=torch.channels_last
    )
    skip = torch.randn(2, 3, 9, 7, device="cuda", dtype=low.dtype, generator=g).to(memory_format=torch.channels_last)
    expected = F.pixel_shuffle(low, scale) + F.interpolate(skip, scale_factor=scale, mode="nearest")
    torch.testing.assert_close(sr_ops.shuffle_residual(low, skip, scale), expected, rtol=0, atol=0)


@pytest.mark.parametrize("act", ["none", "prelu", "leaky"])
def test_deconv_gather(act: str) -> None:
    """Parity conv + gather equals the stride-2 4x4 transposed conv; the gather is exact on the fp16 conv output."""
    from fastforks.shared.up_deconv import parity_weight  # noqa: PLC0415 - next to its kernel test

    g = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randn(2, 12, 5, 9, device="cuda", generator=g, dtype=torch.float64)
    w = torch.randn(12, 16, 4, 4, device="cuda", generator=g, dtype=torch.float64)
    z = F.conv2d(x, parity_weight(w), padding=1)
    n, _, h, wd = x.shape
    ref = z.view(n, 2, 2, 16, h + 1, wd + 1)
    ref = torch.stack([torch.stack([ref[:, a, b, :, a : a + h, b : b + wd] for b in (0, 1)], -1) for a in (0, 1)], -3)
    ref = ref.reshape(n, 16, 2 * h, 2 * wd)  # [n, k, i, a, j, b] -> [n, k, 2i + a, 2j + b]
    torch.testing.assert_close(ref, F.conv_transpose2d(x, w, stride=2, padding=1), rtol=1e-12, atol=1e-12)
    zh = z.half().contiguous(memory_format=torch.channels_last)
    bias = torch.randn(16, device="cuda", generator=g).half()
    slope = torch.randn(16, device="cuda", generator=g).half() if act == "prelu" else None
    v = ref.half() + bias[None, :, None, None]
    expected = F.prelu(v, slope) if slope is not None else F.leaky_relu(v, 0.2) if act == "leaky" else v
    got = sr_ops.deconv_gather(zh, bias, slope, leaky=act == "leaky")
    assert got.is_contiguous(memory_format=torch.channels_last)
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
