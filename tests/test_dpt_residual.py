"""Private DPT fusion maps may be reused after their final read, including disjoint video slices."""

import pytest
import torch

from fastforks.kernels.dpt_fused import ACT_RELU, DptFused
from fastforks.shared.depth_anything_v2.fused import FusedHead, _conv


@pytest.mark.gpu
@pytest.mark.parametrize("with_skip", [False, True])
@torch.inference_mode()
def test_dpt_residual_reuses_only_consumed_buffers(*, with_skip: bool) -> None:
    device = torch.device("cuda")
    head = FusedHead.__new__(FusedHead)
    head.k = DptFused(device)
    channels = 64
    units = [[_conv(torch.nn.Conv2d(channels, channels, 3, padding=1), device) for _ in range(2)] for _ in range(2)]
    head.fusion = [(units[0], units[1], (torch.empty(0), None))]
    source = torch.randn(5, 23, 31, channels, device=device, dtype=torch.float16)
    untouched = source.clone()
    x = source[1:4]
    skip = torch.randn_like(x) if with_skip else None
    original = skip.clone() if skip is not None else None
    relu = (skip if skip is not None else x).relu()
    # Independent outputs for every convolution, as in the unfused workspace allocation.
    expected, activation = x, relu
    if skip is not None:
        t = head._conv(activation, units[0][0], act=ACT_RELU)
        activation = torch.empty_like(skip)
        expected = head._conv(t, units[0][1], res=skip, res2=x, y2=activation)
    t = head._conv(activation, units[1][0], act=ACT_RELU)
    expected = head._conv(t, units[1][1], res=expected)
    actual = head._residual(0, x, skip, relu)
    assert actual.data_ptr() == x.data_ptr()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(relu, activation, rtol=0, atol=0)
    torch.testing.assert_close(skip, original, rtol=0, atol=0)
    assert torch.equal(source[0], untouched[0])
    assert torch.equal(source[4], untouched[4])
