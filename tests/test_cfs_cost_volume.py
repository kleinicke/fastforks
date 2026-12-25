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
def test_disparity_transformer_kernels() -> None:
    """tao_qkv and tao_post against the layer's formula in fp32, on a grid of several passes with a partial last one."""
    from fastforks.kernels import cfs  # noqa: PLC0415 - CUDA only

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda", torch.cuda.current_device())
    kernel = cfs.load(device)
    torch.manual_seed(93)
    c, length = 28, 37
    tokens = 257 * length
    x = torch.randn(tokens, c, device=device, dtype=torch.float16)
    w, b = torch.randn(3, c, c, device=device) * 0.1, torch.randn(3, c, device=device)
    grid = ((31, 1, 1), (128, 1, 1))

    qkv = torch.empty(3, 257, 4, length, 8, device=device, dtype=x.dtype)
    kernel.launch("tao_qkv", *grid, x, tokens, *qkv, *torch.cat([w.flatten(), b.flatten()]).tolist())
    want = torch.einsum("mjc,tc->mtj", w, x.float()) + b[:, None]
    assert not qkv[..., 7].any()
    torch.testing.assert_close(qkv[..., :7].reshape(3, tokens, c).float(), want, rtol=2e-3, atol=2e-3)

    o = torch.randn(257, length, 4, 8, device=device, dtype=x.dtype)
    g, n = 1 + 0.1 * torch.randn(2, c, device=device), 0.1 * torch.randn(2, c, device=device)
    post = (w[0], b[0], g[0], n[0], w[1], b[1], w[2], b[2], g[1], n[1])
    y = F.layer_norm(x + o.transpose(1, 2)[..., :7].reshape(tokens, c).float() @ w[0].T + b[0], (c,), g[0], n[0])
    y = F.layer_norm(y + F.gelu(y @ w[1].T + b[1]) @ w[2].T + b[2], (c,), g[1], n[1])
    kernel.launch("tao_post", *grid, o, x, tokens, length, *torch.cat([p.flatten() for p in post]).tolist())
    torch.testing.assert_close(x.float(), y, rtol=5e-3, atol=5e-3)
