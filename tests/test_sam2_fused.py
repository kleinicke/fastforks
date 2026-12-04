"""SAM 2 kernels: zero-padded attention heads keep the qkv and proj maths; the strided-view pool and the prompt
decoder's matmul attention match upstream."""

import pytest
import torch

from fastforks.promptable_segmentation.models.sam2.fused import _pad_heads, _padded_dim, _pool
from fastforks.promptable_segmentation.models.sam2.model import _attention_math
from fastforks.promptable_segmentation.models.sam2.net.transformer import Attention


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


@pytest.mark.parametrize(("h", "w"), [(8, 8), (7, 9), (3, 5)])
def test_pool_is_floor_max_pool(h: int, w: int) -> None:
    x = torch.randn(2, h, w, 5)[:, :, :, 1:]  # strided input, as the pooled query
    ref = torch.nn.functional.max_pool2d(x.permute(0, 3, 1, 2), 2, 2).permute(0, 2, 3, 1)
    assert torch.equal(_pool(x), ref)


@pytest.mark.parametrize(("nq", "nk", "rate"), [(8, 64, 2), (64, 8, 2), (8, 8, 1)])
def test_attention_math_matches_upstream(nq: int, nk: int, rate: int) -> None:
    torch.manual_seed(0)
    m = Attention(32, 4, downsample_rate=rate).eval()
    q, k = torch.randn(3, nq, 32), torch.randn(3, nk, 32)
    with torch.inference_mode():
        assert torch.allclose(_attention_math(m, q, k, k + 1), m(q, k, k + 1), atol=1e-5)
