"""`fastforks.kernels.bilinear_cl.interpolate` equals PyTorch's bilinear `F.interpolate` bit for bit."""

import pytest
import torch
import torch.nn.functional as F  # noqa: N812

CASES = [
    ((1, 384, 128, 128), (256, 256)),  # BiRefNet's decoder upsample
    ((1, 1536, 32, 32), (64, 64)),
    ((1, 192, 256, 256), (32, 32)),  # downsample
    ((2, 24, 37, 53), (100, 81)),  # odd sizes, batch 2
    ((1, 8, 5, 7), (1, 1)),  # a 1 x 1 output (align_corners scale 0)
]


@pytest.fixture
def dev() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    return torch.device("cuda")


@pytest.mark.parametrize(("shape", "size"), CASES)
@pytest.mark.parametrize("align_corners", [True, False])
def test_same_bits(dev: torch.device, shape: tuple[int, ...], size: tuple[int, int], align_corners: bool) -> None:  # noqa: FBT001
    from fastforks.kernels import bilinear_cl  # noqa: PLC0415

    g = torch.Generator(device=dev).manual_seed(0)
    x = torch.randn(shape, device=dev, generator=g).half().contiguous(memory_format=torch.channels_last)
    ref = F.interpolate(x, size, mode="bilinear", align_corners=align_corners)
    out = bilinear_cl.interpolate(x, size, mode="bilinear", align_corners=align_corners)
    assert out.is_contiguous(memory_format=torch.channels_last)
    assert torch.equal(out, ref)


def test_unsupported_goes_to_torch(dev: torch.device) -> None:
    """NCHW, channels % 8 != 0 and other modes are PyTorch's own calls."""
    from fastforks.kernels import bilinear_cl  # noqa: PLC0415

    x = torch.randn(1, 6, 9, 11, device=dev).half()
    for kw in ({"mode": "bilinear", "align_corners": True}, {"mode": "nearest"}):
        assert torch.equal(bilinear_cl.interpolate(x, (17, 5), **kw), F.interpolate(x, (17, 5), **kw))


@pytest.mark.parametrize(
    ("skip", "x"),
    [
        ((1, 64, 144, 256), (1, 128, 72, 128)),  # ViTMatte's x2 fusion stage
        ((2, 16, 37, 53), (2, 24, 19, 27)),  # odd sizes, batch 2
        ((1, 8, 10, 12), (1, 8, 10, 12)),  # same size: a copy
        ((1, 6, 20, 24), (1, 8, 10, 12)),  # skip channels % 8 != 0: PyTorch
    ],
)
def test_cat_resized(dev: torch.device, skip: tuple[int, ...], x: tuple[int, ...]) -> None:
    """`cat_resized` equals `cat([skip, interpolate(x, skip's size)])` bit for bit, channels-last."""
    from fastforks.kernels import bilinear_cl  # noqa: PLC0415

    g = torch.Generator(device=dev).manual_seed(0)
    s = torch.randn(skip, device=dev, generator=g).half().contiguous(memory_format=torch.channels_last)
    y = torch.randn(x, device=dev, generator=g).half().contiguous(memory_format=torch.channels_last)
    ref = torch.cat([s, F.interpolate(y, skip[-2:], mode="bilinear", align_corners=False)], 1)
    out = bilinear_cl.cat_resized(s, y)
    assert out.is_contiguous(memory_format=torch.channels_last)
    assert torch.equal(out, ref)
