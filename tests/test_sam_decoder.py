"""`shared.sam_decoder`: the mask decoders of SAM and SAM 2 on our kernels against their float32 modules."""

from __future__ import annotations

import copy
from importlib import import_module

import pytest
import torch

from fastforks.promptable_segmentation.models.sam_hq.model import fused_copy
from fastforks.promptable_segmentation.models.sam_hq.net.mask_decoder_hq import MaskDecoderHQ
from fastforks.shared import sam_decoder
from fastforks.shared.sam_prompt.net.prompt_encoder import PromptEncoder
from fastforks.shared.sam_prompt.net.transformer import TwoWayTransformer

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("kind", ["sam_prompt", "sam2", "sam2 high_res"])
@pytest.mark.parametrize("prompts", [1, 3])
def test_decoder_matches_float32(kind: str, prompts: int) -> None:
    torch.manual_seed(0)
    package, high_res = kind.split(maxsplit=1)[0], kind.endswith("high_res")
    nets = [
        import_module(f"fastforks.shared.{package}.net.{n}") for n in ("prompt_encoder", "transformer", "mask_decoder")
    ]
    encoder = nets[0].PromptEncoder(64, (8, 12), (128, 192), 4).cuda()
    transformer = nets[1].TwoWayTransformer(depth=2, embedding_dim=64, num_heads=4, mlp_dim=128)
    more = {"use_high_res_features": True} if high_res else {}
    want = nets[2].MaskDecoder(transformer_dim=64, transformer=transformer, **more).cuda()
    got = copy.deepcopy(want)
    image, tokens = torch.randn(1, 64, 8, 12, device="cuda"), torch.randn(prompts, 3, 64, device="cuda")
    dense, args = torch.randn(prompts, 64, 8, 12, device="cuda"), {}
    if package == "sam2":
        fine = [torch.randn(1, c, 8 * k, 12 * k, device="cuda") for c, k in ((8, 4), (16, 2))]
        args = {"repeat_image": prompts > 1, "high_res_features": fine if high_res else None}
    with torch.inference_mode():
        outputs = [want.predict_masks(image, encoder.get_dense_pe(), tokens, dense, **args)]
        sam_decoder.fuse(encoder, got)
        outputs.append(got.predict_masks(image, encoder.get_dense_pe(), tokens, dense, **args))
    for a, b in zip(*outputs, strict=True):
        if a is not None:
            torch.testing.assert_close(b.float(), a, rtol=1e-3, atol=2e-3 * float(a.abs().max()))


def test_hq_decoder_copy_matches_float32() -> None:
    """The copy for many prompts, made and run as the runner does: the original decoder stays as it was."""
    torch.manual_seed(0)
    encoder = PromptEncoder(64, (8, 12), (128, 192), 4).cuda()
    transformer = TwoWayTransformer(depth=2, embedding_dim=64, num_heads=4, mlp_dim=128)
    decoder = MaskDecoderHQ(transformer_dim=64, transformer=transformer, vit_dim=32).cuda()
    image, tokens = torch.randn(1, 64, 8, 12, device="cuda"), torch.randn(6, 3, 64, device="cuda")
    dense, hq = torch.randn(6, 64, 8, 12, device="cuda"), torch.randn(1, 8, 32, 48, device="cuda")
    with torch.inference_mode():
        want = decoder.predict_masks(image, encoder.get_dense_pe(), tokens, dense, hq)
        copied = fused_copy(encoder, decoder)
        got = copied.predict_masks(image, encoder.get_dense_pe(), tokens, dense, hq)
        again = decoder.predict_masks(image, encoder.get_dense_pe(), tokens, dense, hq)
    assert {p.dtype for p in copied.transformer.parameters()} == {torch.float32}
    for a, b, c in zip(want, got, again, strict=True):
        assert torch.equal(a, c)
        torch.testing.assert_close(b.float(), a, rtol=1e-3, atol=2e-3 * float(a.abs().max()))
