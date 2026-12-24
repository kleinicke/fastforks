"""The `few_rows` kernel: linear layers on a few float32 rows with fp16 weights."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from fastforks.kernels import few_rows


@pytest.mark.gpu
@pytest.mark.parametrize(("k", "n"), [(8, 3), (72, 5), (1000, 9), (2048, 8192), (8192, 2047)])
@pytest.mark.parametrize("rows", [(1, 1), (7,), (2, 32), (33,)])
@pytest.mark.parametrize("bias", [True, False])
def test_matches_torch(k: int, n: int, rows: tuple[int, ...], *, bias: bool) -> None:
    g = torch.Generator("cuda").manual_seed(k + n)
    w = torch.randn(n, k, device="cuda", generator=g).half()
    b = torch.randn(n, device="cuda", generator=g) if bias else None
    x = torch.randn(*rows, k, device="cuda", generator=g)
    want = F.linear(x.double(), w.double(), None if b is None else b.double())
    for rows_ in (x, x.repeat_interleave(2, -1)[..., ::2]):  # contiguous, strided
        got = few_rows.linear(rows_, w, b)
        assert got.shape == want.shape
        assert (got - want).abs().max() < 1e-6 * k**0.5 * 10


@pytest.mark.gpu
def test_empty_and_other_inputs() -> None:
    w = torch.randn(5, 16, device="cuda").half()
    assert few_rows.linear(torch.zeros(2, 0, 16, device="cuda"), w).shape == (2, 0, 5)
    for x, weight in ((torch.zeros(1, 16).half(), w), (torch.zeros(1, 16), w.float()), (torch.zeros(1, 15), w[:, :15])):
        with pytest.raises(ValueError, match="float32 rows"):
            few_rows.linear(x.cuda(), weight)


@pytest.mark.gpu
@torch.inference_mode()
def test_halve_takes_the_large_layers() -> None:
    net = nn.Sequential(nn.Linear(9, 1024), nn.Linear(1024, 1024), nn.Linear(1024, 9)).cuda()
    x = torch.randn(1, 4, 9, device="cuda")
    want = net(x)
    few_rows.halve(net)
    assert [m.weight.dtype for m in net] == [torch.float32, torch.float16, torch.float32]
    torch.testing.assert_close(net(x), want, rtol=2e-3, atol=2e-3)
