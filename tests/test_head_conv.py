"""`head_conv.head3x3` (MatAnyone's logit heads): `epilogue(conv3x3(relu?(x)) + b)` against the float64 PyTorch conv."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from fastforks._core import kernels

CL = torch.channels_last


@pytest.mark.gpu
@pytest.mark.parametrize("c", [8, 16, 32, 64])
@pytest.mark.parametrize(("n", "hw"), [(1, (37, 53)), (3, (1, 9)), (2, (64, 33))])
@pytest.mark.parametrize("residual", [None, "add", "sigmoid"])
@pytest.mark.parametrize("relu", [True, False])
@pytest.mark.parametrize("weight_layout", [torch.contiguous_format, CL])  # a channels-last module stores CL weights
def test_head3x3(  # noqa: PLR0913 - parametrized case
    c: int, n: int, hw: tuple[int, int], residual: str | None, weight_layout: torch.memory_format, *, relu: bool
) -> None:
    from fastforks.kernels import head_conv  # noqa: PLC0415 - needs the GPU library

    dev = torch.device("cuda")
    kernels.reset_fallbacks()
    g = torch.Generator(device=dev).manual_seed(c + n)
    x = torch.randn(n, c, *hw, device=dev, generator=g).half().contiguous(memory_format=CL)
    w = (torch.randn(1, c, 3, 3, device=dev, generator=g) / (9 * c) ** 0.5).contiguous(memory_format=weight_layout)
    b = None if residual == "add" else torch.randn(1, device=dev, generator=g)  # also the null-bias path
    last = None if residual is None else torch.randn(n, 1, *hw, device=dev, generator=g)
    xd = x.double().relu() if relu else x.double()
    ref = F.conv2d(xd, w.double(), None if b is None else b.double(), padding=1)
    if residual == "add":
        ref = last.double() + ref
    elif residual == "sigmoid":
        ref = last.double() + (torch.sigmoid(ref) - 0.5) * 2
    out = torch.full((n, 1, *hw), float("nan"), device=dev)
    head_conv.head3x3(x, w, b, out, relu=relu, last=last, residual=residual)
    assert not kernels.fallbacks()
    err = (out.double() - ref).abs()
    # float32 products and sums over 9 * c terms of magnitude ~1: a few float32 ulps of the result
    assert bool((err <= 2e-6 * (1 + ref.abs())).all()), err.max().item()
