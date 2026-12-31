"""Given camera intrinsics need an inverse, which torch's CUDA linalg library cannot compute on a Jetson."""

import pytest
import torch

from fastforks._core import small_linalg
from fastforks.depth.models.unidepth_v2.net.utils import PinholeCamera
from fastforks.depth.models.unik3d.net import pinhole_rays

K = torch.tensor([[[500.0, 0, 320], [0, 510, 240], [0, 0, 1]], [[300.0, 0, 100], [0, 300, 90], [0, 0, 1]]])


def test_inverse_is_torchs() -> None:
    assert torch.equal(small_linalg.inverse(K), torch.inverse(K))


@pytest.mark.gpu
@pytest.mark.parametrize("host", [None, True])
def test_rays_of_given_intrinsics(monkeypatch: pytest.MonkeyPatch, *, host: bool | None) -> None:
    """As on the CPU; `host`: the route of a Jetson, on every GPU."""
    if host:
        monkeypatch.setattr(small_linalg, "host_linalg", lambda _: True)
    k = K.cuda()
    assert small_linalg.inverse(k).device == k.device
    torch.testing.assert_close(small_linalg.inverse(k).cpu(), torch.inverse(K))
    torch.testing.assert_close(pinhole_rays(k, 28, 42).cpu(), pinhole_rays(K, 28, 42), rtol=0, atol=1e-5)
    uv = torch.rand(2, 2, 28, 42) * 40
    torch.testing.assert_close(
        PinholeCamera(k).unproject(uv.cuda()).cpu(), PinholeCamera(K).unproject(uv), rtol=0, atol=1e-5
    )
