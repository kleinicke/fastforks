"""SAM 2 kernels encoder: zero-padded attention heads keep the qkv and proj maths."""

import pytest
import torch

from fastforks.promptable_segmentation.models.sam2.fused import _pad_heads, _padded_dim


@pytest.mark.parametrize(("heads", "d"), [(2, 56), (4, 56), (8, 40)])
def test_padded_heads_keep_qkv_and_proj(heads: int, d: int) -> None:
    torch.manual_seed(0)
    c, dp = 3 * heads * d // 2, 64
    qkv, proj = torch.nn.Linear(c, 3 * heads * d), torch.nn.Linear(heads * d, c)
    x = torch.randn(5, c)
    w, b = _pad_heads(qkv.weight.detach(), heads, d, dp, 0), _pad_heads(qkv.bias.detach(), heads, d, dp, 0)
    padded = (x @ w.T + b).view(5, 3, heads, dp)
    assert torch.allclose(padded[..., :d], qkv(x).view(5, 3, heads, d), atol=1e-5)
    assert not padded[..., d:].any()
    o = torch.randn(5, heads, d)
    o_padded = torch.nn.functional.pad(o, (0, dp - d)).reshape(5, -1)
    pw = _pad_heads(proj.weight.detach(), heads, d, dp, 1)
    assert torch.allclose(o_padded @ pw.T + proj.bias, proj(o.reshape(5, -1)), atol=1e-5)


def test_padded_dim() -> None:
    assert [_padded_dim(d) for d in (56, 48, 64, 72, 96, 60)] == [64, 64, None, None, None, None]
