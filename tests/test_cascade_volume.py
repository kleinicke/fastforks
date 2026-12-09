"""The vectorised Cas-GwcNet volume (`cascade_volume`) against `cfnet_volume.cascade`, bit for bit."""

import pytest
import torch

from fastforks._core.errors import KernelUnavailableError
from fastforks.kernels import cascade_volume, cfnet_volume


@pytest.mark.gpu
@pytest.mark.parametrize(("groups", "cc", "per_pixel"), [(5, 3, True), (4, 6, False), (0, 7, True)])
def test_cascade_matches_cfnet_volume(groups: int, cc: int, *, per_pixel: bool) -> None:
    try:
        cascade_volume.load(torch.device("cuda"))
    except KernelUnavailableError:
        pytest.skip("cascade_volume binary not built")
    rng = torch.Generator(device="cuda").manual_seed(3)
    b, d, h, w = 2, 6, 9, 23

    def plane(c: int) -> torch.Tensor | None:
        x = torch.randn(b, c, h, w, device="cuda", generator=rng).mul(3).half()
        return x.contiguous(memory_format=torch.channels_last) if c else None

    features = (plane(8 * groups), plane(8 * groups), plane(cc), plane(cc))
    if per_pixel:  # in and out of the image, fractional
        samples = torch.rand(b, d, h, w, device="cuda", generator=rng).mul(w + 6).sub(3)
    else:
        samples = torch.arange(d, device="cuda", dtype=torch.float32).mul(2.5).view(1, d, 1, 1)
    got = cascade_volume.cascade(features, samples, groups, 0.25)
    want = cfnet_volume.cascade(features, samples, groups, 0.25)
    assert got is not None
    assert got.stride() == want.stride()
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


@pytest.mark.gpu
def test_cascade_declines_other_group_widths() -> None:
    plane = torch.zeros(1, 32, 4, 4, device="cuda", dtype=torch.float16)
    samples = torch.zeros(1, 2, 1, 1, device="cuda")
    assert cascade_volume.cascade((plane, plane, plane[:, :2], plane[:, :2]), samples, 2, 1.0) is None
