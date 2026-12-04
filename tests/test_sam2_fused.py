"""SAM 2 kernels: every variant's head dim has a flash_hacc kernel; the strided-view pool and the prompt decoder's
matmul attention match upstream."""

from typing import Any

import pytest
import torch

from fastforks import model_card
from fastforks.kernels import flash_hacc
from fastforks.promptable_segmentation.models.sam2.fused import _pool
from fastforks.promptable_segmentation.models.sam2.model import _attention_math
from fastforks.promptable_segmentation.models.sam2.net.transformer import Attention


@pytest.mark.parametrize("variant", model_card("sam2.1-hiera-tiny").variants, ids=lambda v: v.id)
def test_head_dims_are_native(variant: Any) -> None:
    """Every Hiera stage doubles the width and the heads: one head dim per variant, a native flash_hacc one."""
    assert variant.params["embed_dim"] // variant.params["num_heads"] in flash_hacc.NATIVE_DIMS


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
