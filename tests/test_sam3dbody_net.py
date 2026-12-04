"""Weight-free: SAM 3D Body's float16 key / value projections (the kernels runner's cross-attention) match float32."""

from __future__ import annotations

import copy

import pytest
import torch

from fastforks.pose.models.sam3dbody import net


@pytest.mark.parametrize("tokens", [1, 64])
def test_half_context_attention_matches_float32(tokens):
    torch.manual_seed(0)
    ref = net.Attention(net.CONTEXT).eval()
    half = copy.deepcopy(ref)
    half.half_context_()
    query = torch.randn(2, 5, net.DIM)
    key, value = torch.randn(2, tokens, net.CONTEXT), torch.randn(2, tokens, net.CONTEXT)
    with torch.inference_mode():
        want, got = ref(query, key, value), half(query, key, value)
    assert half.k_proj.weight.dtype == half.v_proj.weight.dtype == torch.float16
    assert half.q_proj.weight.dtype == half.proj.weight.dtype == torch.float32
    assert got.dtype == torch.float32
    torch.testing.assert_close(got, want, atol=2e-3, rtol=1e-2)
