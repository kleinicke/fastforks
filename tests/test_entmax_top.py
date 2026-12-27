"""`entmax_top`: the sorted top-512 of FlexGlue's 1.5-entmax readout, bit-equal to `torch.topk` and the float32 ops."""

import pytest
import torch

from fastforks._core.errors import KernelUnavailableError
from fastforks.kernels import entmax_top
from fastforks.matching.models.flexglue.net.flexglue import entmax15_top


def _require() -> None:
    try:
        entmax_top.load(torch.device("cuda"))
    except KernelUnavailableError:
        pytest.skip("entmax_top binary not built")


def _check(scores: torch.Tensor, scale: torch.Tensor) -> None:
    for got, want in zip(entmax_top.top512(scores, scale), entmax15_top(scores, 512, scale), strict=True):
        assert got.shape == want.shape
        nan = want.isnan()  # inf - inf where +inf ties the maximum: the same NaN places, the other bits equal
        assert torch.equal(got.isnan(), nan)
        assert torch.equal(got[~nan], want[~nan])


@pytest.mark.gpu
@pytest.mark.parametrize("n", [513, 4096, 4097, 8192])
def test_top512_bit_equal(n: int) -> None:
    _require()
    g = torch.Generator(device="cuda").manual_seed(n)
    scale = torch.tensor(10.3, device="cuda")
    _check(torch.randn(1, 300, n, device="cuda", generator=g), scale)
    # few distinct values: ties at the maximum and across the 512th place, the first maximum's index
    _check(torch.randint(-3, 4, (2, 50, n), device="cuda", generator=g).float(), scale)
    x = torch.randn(1, 64, n, device="cuda", generator=g)
    x[..., ::7] = 0.5  # ties beyond the maximum, -0 / +0, infinities
    x[0, :8, n // 3 :: 5] = 4.0
    x[0, 8:16] = -0.0
    x[0, 16:24, ::3] = 0.0
    x[0, 24:32, ::11] = float("inf")
    x[0, 32:40, ::2] = float("-inf")
    _check(x, scale)


@pytest.mark.gpu
def test_top512_rejects() -> None:
    _require()
    scale = torch.tensor(1.0, device="cuda")
    for bad in (torch.zeros(2, 512, device="cuda"), torch.zeros(2, 8193, device="cuda"), torch.zeros(4, 600)):
        with pytest.raises(ValueError, match="entmax_top"):
            entmax_top.top512(bad, scale)
    with pytest.raises(ValueError, match="entmax_top"):
        entmax_top.top512(torch.zeros(2, 600, device="cuda").half(), scale)
