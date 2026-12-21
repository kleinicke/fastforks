"""Portable oneDNN visual blocks and their exact fallback."""

import pytest
import torch

from fastforks.promptable_segmentation.models.sam3.net.sam3 import ViT, rope_pairs, rope_tables, rotate_visual_pairs


@pytest.mark.skipif(not torch.backends.mkldnn.is_available(), reason="requires oneDNN")
@pytest.mark.parametrize("batch", [1, 3])
def test_cpu_mlp_matches_visual_backbone(batch: int, monkeypatch: pytest.MonkeyPatch) -> None:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        model = ViT(128, 2, 2, 384, 2, 3, (1,)).eval()
        model.pack(cpu_fused_mlp=True)
        pixels = torch.randn(batch, 3, 12, 12)
    ropes = {
        size: rope_pairs(*rope_tables(side, scale), torch.float32) for size, side, scale in [(3, 3, 1.0), (0, 6, 0.5)]
    }
    calls = []
    model.layers[0].register_forward_pre_hook(
        lambda _layer, _args, kwargs: calls.append(kwargs["fuse_mlp"]), with_kwargs=True
    )
    with torch.inference_mode():
        baseline = model(pixels, ropes, allow_fused_mlp=False)
        monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
        torch.testing.assert_close(model(pixels, ropes), baseline, rtol=2e-5, atol=2e-6)
        monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
        torch.testing.assert_close(model(pixels, ropes), baseline, rtol=0, atol=0)
    with torch.enable_grad():
        monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
        pixels.requires_grad_()
        model(pixels, ropes).sum().backward()
        assert pixels.grad is not None
        assert pixels.grad.isfinite().all()
    assert calls == [False, True, False, False]


@pytest.mark.parametrize(("batch", "side"), [(1, 25), (3, 7)])
def test_cpu_visual_rope_preserves_pair_rounding(batch: int, side: int) -> None:
    generator = torch.Generator().manual_seed(307)
    pairs = torch.randn(batch, side * side, 3, 2, 32, 2, generator=generator)[:, :, :2]
    c, s = rope_pairs(*rope_tables(side, 0.75), torch.float32)
    expected = torch.addcmul(pairs * c, pairs.flip(-1), s).flatten(-2)
    with torch.inference_mode():
        actual = rotate_visual_pairs(pairs, c, s)
    assert torch.equal(actual, expected)
    assert actual.is_contiguous()
