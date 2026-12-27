"""`birefnet_ops`: BiRefNet's detail branch (two 3x3 convs and a 1x1 projection) as one float32 kernel."""

import pytest
import torch
import torch.nn.functional as F

from fastforks._core.errors import KernelUnavailableError
from fastforks.kernels import birefnet_ops


def _convs(m: int, c: int) -> tuple[torch.nn.Conv2d, torch.nn.Conv2d, torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    conv1, conv2 = torch.nn.Conv2d(3, m, 3, 1, 1), torch.nn.Conv2d(m, c, 3, 1, 1)
    return conv1, conv2, torch.randn(1, c, 1, 1) / c**0.5, torch.randn(1)


@pytest.mark.gpu
@pytest.mark.parametrize("channels_last", [False, True])
def test_detail_head_is_the_three_convs(*, channels_last: bool) -> None:
    """Every pixel, the borders included, equals float64 `proj(conv2(conv1(x)))` to float32 rounding."""
    try:
        birefnet_ops.load(torch.device("cuda"))
    except KernelUnavailableError:
        pytest.skip("birefnet_ops binary not built")
    conv1, conv2, pw, pb = _convs(64, 48)
    g = torch.Generator().manual_seed(1)
    x = torch.randn(2, 3, 37, 45, generator=g).half()
    ref = F.conv2d(conv2.double()(conv1.double()(x.double())), pw.double(), pb.double())
    base = torch.randn(2, 1, 37, 45, generator=g)
    xc = x.cuda().contiguous(memory_format=torch.channels_last if channels_last else torch.contiguous_format)
    w = birefnet_ops.fold_detail(conv1, conv2, pw, pb).cuda()
    got = birefnet_ops.detail_head(xc, base.cuda(), w).cpu().double()
    torch.testing.assert_close(got - base.double(), ref, atol=2e-5, rtol=1e-5)


def test_fold_detail_rejects_other_geometries() -> None:
    conv1, conv2, pw, pb = _convs(8, 4)
    with pytest.raises(ValueError, match="padding 1"):
        birefnet_ops.fold_detail(conv1, torch.nn.Conv2d(8, 4, 3, 1, 0), pw, pb)
    with pytest.raises(ValueError, match="projection"):
        birefnet_ops.fold_detail(conv1, conv2, pw[:, :3], pb)


def test_detail_head_rejects_cpu_tensors() -> None:
    with pytest.raises(ValueError, match="fp16 CUDA"):
        birefnet_ops.detail_head(
            torch.zeros(1, 3, 4, 4, dtype=torch.float16), torch.zeros(1, 1, 4, 4), torch.zeros(birefnet_ops.WEIGHTS)
        )
