"""SAM 3 CUDA decoder constants, projection layouts and repeated refinement."""

from __future__ import annotations

import pytest
import torch

from fastforks.promptable_segmentation.models.sam3.decoder import prepare_decoder
from fastforks.promptable_segmentation.models.sam3.net.sam3 import Attention, DetrDecoder
from fastforks.promptable_segmentation.models.sam3.params import GRID


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@torch.inference_mode()
def test_initial_queries_match_uncached_refinement(dtype: torch.dtype) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    if torch.get_float32_matmul_precision() != "highest":
        pytest.skip("needs float32 matmul precision")
    torch.manual_seed(55)
    decoder = DetrDecoder(depth=2, queries=200).cuda().eval()
    for module in decoder.modules():
        if isinstance(module, Attention):
            module.to(dtype)
    weights = {k: v.clone() for k, v in decoder.state_dict().items()}

    def inputs(batch: int, h: int, w: int, tokens: int) -> tuple:
        vision = torch.randn(batch, h * w, 256, device="cuda")
        prompt = torch.randn(batch, tokens, 256, device="cuda")
        mask = torch.zeros(batch, 1, 1, tokens, device="cuda")
        mask[..., -1] = -torch.inf
        return vision, torch.randn_like(vision), prompt, (h, w), mask

    cases = [inputs(1, GRID, GRID, 4), inputs(1, GRID, GRID, 16), inputs(2, 8, 12, 8)]
    expected = [decoder(*args) for args in cases]
    prepare_decoder(decoder)
    assert hasattr(decoder, "initial")
    actual = decoder.state_dict()
    assert actual.keys() == weights.keys()
    for key, tensor in weights.items():
        assert torch.equal(tensor, actual[key])
    for args, result in zip(cases, expected, strict=True):
        torch.testing.assert_close(decoder(*args), result, rtol=0, atol=0)
