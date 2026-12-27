"""LoFTR: the cards, the matching size and the position encoding of both variants."""

from __future__ import annotations

import pytest
import torch

from fastforks import matching
from fastforks._core import registry
from fastforks.matching._pairs import PairCache
from fastforks.matching.models.loftr.model import Matcher, Params, Portable, _coarse_matches, resized_size
from fastforks.matching.models.loftr.net.loftr import (
    FinePreprocess,
    LocalFeatureTransformer,
    LoFTR,
    linear_attention,
    sine_encoding,
)


def test_cards() -> None:
    cards = {v.id: (c, v) for c, v in registry.cards("matching").values() if c.family == "loftr"}
    assert sorted(cards) == ["loftr-indoor", "loftr-outdoor"]
    for mid, (card, variant) in cards.items():
        assert dict(card.options) == {"long_side": 840}  # upstream's MegaDepth test size
        assert set(variant.outputs or card.outputs) == {"keypoints1", "keypoints2", "pairs", "scores"}
        assert mid in matching.list_models()
    assert cards["loftr-outdoor"][1].params == {"temp_bug_fix": False, "border_rm": 2}
    assert cards["loftr-indoor"][1].params == {"temp_bug_fix": True, "border_rm": 0}


def test_resized_size() -> None:
    assert resized_size(384, 512, 840) == (624, 840)  # 630 cut down to a multiple of 8
    assert resized_size(480, 640, 0) == (480, 640)
    assert resized_size(483, 645, 0) == (480, 640)


def test_too_small() -> None:
    m = Matcher(Params(temp_bug_fix=True, border_rm=0, threshold=0.2, long_side=0))
    with pytest.raises(ValueError, match="too small for LoFTR"):
        m.prepare(torch.zeros(1, 3, 12, 64))


def test_sine_encoding_bug_fix() -> None:
    """The fixed encoding divides the frequencies by d_model / 2; the original one (outdoor weights) does not."""
    fixed = sine_encoding(8, 2, 3, temp_bug_fix=True, device=torch.device("cpu"))
    buggy = sine_encoding(8, 2, 3, temp_bug_fix=False, device=torch.device("cpu"))
    assert fixed.shape == buggy.shape == (1, 8, 2, 3)
    torch.testing.assert_close(fixed[0, 0, 0], torch.arange(1, 4.0).sin())  # x + 1, frequency 1
    assert not torch.allclose(fixed[0, 4], buggy[0, 4])


@pytest.mark.parametrize("indices", [[], [0, 2]])
def test_fine_windows_support_empty_matches(indices: list[int]) -> None:
    preprocess = FinePreprocess(d_model_c=8, d_model_f=4, window=3)
    fine = torch.randn(1, 4, 4, 4)
    coarse = torch.randn(1, 4, 8)
    ids = torch.tensor(indices, dtype=torch.long)
    left, right = preprocess(fine, fine, coarse, coarse, ids, ids, stride=2)
    assert left.shape == right.shape == (len(indices), 9, 4)
    torch.testing.assert_close(left, right)
    transformer = LocalFeatureTransformer(4, 1, ("self", "cross"))
    left, right = transformer(left, right)
    assert left.shape == right.shape == (len(indices), 9, 4)


@pytest.mark.parametrize("budget", [0, 40_000, 4_000_000])
@torch.inference_mode()
def test_loftr_reuse_keeps_backbone_batch_size(budget: int) -> None:
    torch.manual_seed(130)
    runner = Portable.__new__(Portable)
    runner.net = Matcher(Params(temp_bug_fix=True, border_rm=0, threshold=0, long_side=0)).eval()
    images = [torch.rand(1, 3, 32, w) for w in (48, 48, 64)]
    pairs = [(0, 1), (0, 2), (1, 0), (2, 0), (0, 0)]
    expected = [runner(images[i], images[j]) for i, j in pairs]
    batches = []
    runner.net.loftr.backbone.register_forward_pre_hook(lambda _, args: batches.append(args[0].shape[0]))
    cache = PairCache(pairs, budget)
    for i, (a, b) in enumerate(pairs):
        first = cache.get(a, lambda index=a: runner.describe(images[index]))
        second = cache.get(b, lambda index=b: runner.describe(images[index]))
        result = runner.match_cached(images[a], images[b], (first, second), cache, (a, b))
        torch.testing.assert_close(result, expected[i], rtol=0, atol=0)
        cache.done((a, b))
        assert cache.bytes <= budget
    assert cache.bytes == 0
    if budget == 4_000_000:
        assert batches == [2, 1, 1]
    assert "features" not in vars(runner.net.loftr)


@pytest.mark.gpu
def test_window_attention_is_linear_attention() -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    from fastforks.kernels import dual_softmax  # noqa: PLC0415 - loads the kernels

    torch.manual_seed(0)
    q, k, v = (torch.randn(7, 25, 128, device="cuda").half() for _ in range(3))
    want = linear_attention(q.float(), k.float(), v.float(), 8)
    torch.testing.assert_close(dual_softmax.window_attention(q, k, v).float(), want, rtol=0, atol=2e-3)


@pytest.mark.gpu
@pytest.mark.parametrize("border_rm", [0, 2])
@torch.inference_mode()
def test_kernel_coarse_matches_are_upstreams(border_rm: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    torch.manual_seed(0)
    net = LoFTR(temp_bug_fix=True, border_rm=border_rm)
    f0 = torch.randn(1, 12 * 20, 256, device="cuda")
    f1 = torch.cat((f0[:, torch.randperm(240, device="cuda")], torch.randn(1, 60, 256, device="cuda")), 1)
    want = net.coarse_matches(f0, f1, (12, 20), (15, 20))
    rows, cols, scores = _coarse_matches(net, f0.half(), f1.half(), (12, 20), (15, 20))
    assert len(want[0]) > 50
    assert torch.equal(rows, want[0])
    assert torch.equal(cols, want[1])
    torch.testing.assert_close(scores, want[2], rtol=1e-3, atol=1e-4)
