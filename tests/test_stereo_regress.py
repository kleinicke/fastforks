"""The one-kernel stereo test tail (`stereo_regress`) against the row-chunked PyTorch tail."""

import pytest
import torch

from fastforks._core.errors import KernelUnavailableError
from fastforks.kernels import stereo_regress
from fastforks.stereo._regress import upsample_softmax_regress


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize(("d", "factor", "per_pixel"), [(48, 4, False), (12, 4, True), (8, 1, True), (200, 1, False)])
def test_upsample_soft_argmax_matches_chunked_tail(dtype: torch.dtype, d: int, factor: int, *, per_pixel: bool) -> None:
    try:
        stereo_regress.load(torch.device("cuda"))
    except KernelUnavailableError:
        pytest.skip("stereo_regress binary not built")
    rng = torch.Generator(device="cuda").manual_seed(5)
    b, h, w = 2, 7, 13
    big = (d * factor, h * factor, w * factor)
    cost = (4 * torch.randn(b, 1, d, h, w + 3, device="cuda", generator=rng)).to(dtype)[..., 1 : w + 1]  # strided
    values = torch.arange(big[0], device="cuda", dtype=torch.float32).view(1, -1, 1, 1)
    if per_pixel:
        values = values + torch.rand(b, 1, *big[1:], device="cuda", generator=rng).mul(9)
        values = values.contiguous(memory_format=torch.channels_last)  # strided
    got = stereo_regress.upsample_soft_argmax(cost, *big, values if per_pixel or factor == 1 else None)
    assert got is not None
    torch.testing.assert_close(got, upsample_softmax_regress(cost, values, big[1], big[2]), rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize(("d", "factor", "rows"), [(12, 4, 64), (6, 4, 5), (8, 1, 3)])
@pytest.mark.parametrize("kind", ["index", "uniform", "per_pixel"])
def test_chunked_tail_matches_the_full_upsample(d: int, factor: int, rows: int, kind: str) -> None:
    """The row-chunked tail (GwcNet, PSMNet, CasGwcNet) is upstream's full-volume upsample + softmax + regression."""
    rng = torch.Generator().manual_seed(3)
    b, h, w = 2, 5, 7
    big = (d * factor, h * factor, w * factor)
    cost = 4 * torch.randn(b, 1, d, h, w, generator=rng)
    values = torch.arange(big[0], dtype=torch.float32).view(1, -1, 1, 1)
    if kind == "per_pixel":
        values = values + torch.rand(b, 1, *big[1:], generator=rng).mul(9)
    up = torch.nn.functional.interpolate(cost, size=big, mode="trilinear", align_corners=False).squeeze(1)
    want = torch.sum(torch.softmax(up, 1) * values, 1)
    got = upsample_softmax_regress(cost, big[0] if kind == "index" else values, big[1], big[2], rows)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-4)
    with pytest.raises(ValueError, match="integer multiple"):
        upsample_softmax_regress(cost, big[0] + 1 if kind == "index" else values[:, 1:], big[1], big[2])
