"""C-FS-S cost volume and disparity attention kernels."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from fastforks.stereo.models.c_foundationstereo.kernels import inference


def _loops(fl: torch.Tensor, fr: torch.Tensor, d: int, groups: int, *, normalize: bool) -> torch.Tensor:
    """TAO: group-wise correlation and the concatenated features per disparity, zero where x < disparity."""
    b, c, h, w = fl.shape
    a = fl.reshape(b, groups, c // groups, h, w)
    z = fr.reshape(b, groups, c // groups, h, w)
    if normalize:
        a, z = F.normalize(a, dim=2), F.normalize(z, dim=2)
    gwc = torch.zeros(b, groups, d, h, w)
    cat = torch.zeros(b, 2 * c, d, h, w)
    for i in range(min(d, w)):
        gwc[:, :, i, :, i:] = (a[..., i:] * z[..., : w - i]).sum(2)
        cat[:, :c, i] = fl
        cat[:, c:, i, :, i:] = fr[..., : w - i]
    for i in range(min(d, w), d):
        cat[:, :c, i] = fl
    return torch.cat([gwc, cat], 1)


@pytest.mark.parametrize(
    ("shape", "d", "groups", "normalize"),
    [
        ((1, 16, 21, 30), 12, 4, True),  # H not a multiple of the row block
        ((2, 8, 5, 9), 12, 2, False),  # batch 2, more disparities than columns
    ],
)
def test_cost_volume_matches_loops(shape: tuple[int, int, int, int], d: int, groups: int, normalize: bool) -> None:  # noqa: FBT001
    torch.manual_seed(0)
    fl, fr = torch.randn(shape), torch.randn(shape)
    got = inference._cost_volume(fl, fr, nn.Identity(), d, groups, normalize=normalize)
    want = _loops(fl, fr, d, groups, normalize=normalize)
    assert got.shape == want.shape
    assert got.dtype == torch.float16
    torch.testing.assert_close(got.float(), want, atol=2e-3, rtol=1e-3)


@pytest.mark.gpu
def test_projection_grid_stride() -> None:
    """Use multiple grid passes and a partial last warp group, with identical half rounding."""
    from fastforks.kernels import cfs  # noqa: PLC0415 - CUDA only

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda", torch.cuda.current_device())
    kernel = cfs.load(device)
    torch.manual_seed(93)
    length = 37
    tokens = 257 * length
    x = torch.randn(tokens, 28, device=device, dtype=torch.float16)
    weight = torch.randn(3, 28, 28, device=device) * 0.1
    bias = torch.randn(3, 28, device=device)
    post = torch.randn(3 * 28 * 28 + 7 * 28, device=device) * 0.1

    def project(blocks: int) -> tuple[torch.Tensor, torch.Tensor]:
        grid = ((blocks, 1, 1), (128, 1, 1))
        qkv = torch.zeros(3, tokens, 32, device=device, dtype=x.dtype)
        kernel.launch("tao_qkv", *grid, x, tokens, length, weight, bias, qkv[0], qkv[1], qkv[2])
        y = x.clone()
        kernel.launch("tao_post", *grid, qkv[2], y, tokens, length, post)
        return qkv, y

    torch.testing.assert_close(project(31), project((tokens + 3) // 4), rtol=0, atol=0)
