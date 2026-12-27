"""LightGlue sparse matchers: cards, matched points, the long-side resize, the packed forward, the MLX runners."""

from __future__ import annotations

import copy
import functools
from typing import Any

import numpy as np
import pytest
import torch

import fastforks
from fastforks import matching
from fastforks._core import registry
from fastforks._core.errors import WeightsError
from fastforks.matching import SparseMatchingResult
from fastforks.matching.models.lightglue.model import Matcher, Params
from fastforks.shared.lightglue import LightGlue, batched, match_many, prepare, resize_long


def test_cards() -> None:
    cards = {v.id: (c, v) for c, v in registry.cards("matching").values() if c.family == "lightglue"}
    assert sorted(cards) == ["aliked-lightglue", "disk-lightglue"]
    for mid, (card, variant) in cards.items():
        assert dict(card.options) == {
            "max_keypoints": 2048,
            "long_side": 1024,
            "cuda_graphs": True,
            "pack_pairs": True,
        }  # upstream's match_pair
        assert set(variant.outputs or card.outputs) == {"keypoints1", "keypoints2", "pairs", "scores"}
        assert mid in matching.list_models()


def test_matches_index_the_keypoints() -> None:
    k1, k2 = torch.arange(10.0).reshape(5, 2), -torch.arange(6.0).reshape(3, 2)
    r = SparseMatchingResult(k1, k2, torch.tensor([[4, 0], [1, 2]]), torch.tensor([0.9, 0.2]), "m", None)  # type: ignore[arg-type]
    p1, p2 = r.matches()
    assert torch.equal(p1, k1[[4, 1]])
    assert torch.equal(p2, k2[[0, 2]])
    p1, p2 = r.matches(score_threshold=0.5)
    assert torch.equal(p1, k1[[4]])
    assert torch.equal(p2, k2[[0]])


def test_resize_long_keeps_the_aspect() -> None:
    x = torch.rand(1, 3, 48, 64)
    assert resize_long(x, 32).shape[-2:] == (24, 32)
    assert resize_long(x.transpose(-1, -2), 32).shape[-2:] == (32, 24)


def _features(gen: torch.Generator, n: int, size: tuple[int, int]) -> dict[str, torch.Tensor]:
    w, h = size
    return {
        "keypoints": torch.rand(1, n, 2, generator=gen) * torch.tensor([w, h], dtype=torch.float32),
        "descriptors": torch.nn.functional.normalize(torch.randn(1, n, 128, generator=gen), dim=-1),
        "image_size": torch.tensor([[w, h]], dtype=torch.float32),
    }


def _adaptive_case() -> tuple[LightGlue, list[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]]]:
    """A random-weight LightGlue whose stop and pruning rules fire at different layers for different pairs, and its
    pairs (the last: no keypoints on one side)."""
    gen = torch.Generator().manual_seed(0)
    torch.manual_seed(0)
    net = LightGlue(features="aliked").eval()
    net.confidence_thresholds = torch.linspace(0.42, 0.56, net.conf.n_layers)
    net.conf.width_confidence = 0.5
    net.conf.filter_threshold = 0.0  # random weights give tiny scores: every mutual nearest neighbour counts
    net.pruning_keypoint_thresholds = {**net.pruning_keypoint_thresholds, "cpu": 8, "flash": 8}
    sizes = [(64, 48), (80, 40), (32, 32), (48, 64), (64, 64)]
    feats = [(_features(gen, 10 + 7 * k, sizes[k]), _features(gen, 30 - 5 * k, sizes[-1 - k])) for k in range(5)]
    feats.append((_features(gen, 0, sizes[0]), feats[0][1]))
    return net, feats


def _check_adaptive(singles: list[dict[str, Any]]) -> None:
    assert len({s["stop"] for s in singles}) > 1  # several stop layers in the batch
    assert any(int((s["prune0"] > 1).sum()) for s in singles)  # pruning happened
    assert sum(len(s["matches"][0]) for s in singles) >= 10  # enough matches for the comparison to mean something


def test_match_many_equals_the_per_pair_forward() -> None:
    """The packed forward of many pairs gives every pair the matches of upstream's forward, with its own adaptive
    depth (stop layer) and width (pruning)."""
    net, feats = _adaptive_case()
    with torch.inference_mode():
        outs = match_many(net, feats)
        singles = [net({"image0": f0, "image1": f1}) for f0, f1 in feats]
    _check_adaptive(singles)
    for out, single in zip(outs, singles, strict=True):
        assert torch.equal(out["matches"], single["matches"][0])
        assert torch.allclose(out["scores"], single["scores"][0], atol=1e-5)
    assert outs[-1]["matches"].shape == (0, 2)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@torch.inference_mode()
def test_match_many_does_not_prune_survivors_twice(device: str) -> None:
    """Emptying one pair must not discard the low-confidence points of another pair."""

    class Confidence(torch.nn.Module):
        def forward(self, a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            # Only the first pair's left side has confident tokens. The other side and pair stay uncertain.
            left = a.new_zeros(a.shape[:-1])
            if a.shape[-2] != 5:
                left[..., :3] = 1
            return left, b.new_zeros(b.shape[:-1])

    torch.manual_seed(4)
    gen = torch.Generator().manual_seed(7)
    net = LightGlue(features=None, input_dim=128, descriptor_dim=32, n_layers=2, flash=False).eval().to(device)
    net.conf.depth_confidence = 1.0  # no early stopping
    net.conf.filter_threshold = 0.0
    net.pruning_keypoint_thresholds = {**net.pruning_keypoint_thresholds, device: 0}
    net.token_confidence[0] = Confidence()
    head: Any = net.log_assignment[0]
    head.matchability.weight.zero_()
    head.matchability.bias.fill_(-20)  # all confident tokens will be pruned

    def points(n: int) -> dict[str, torch.Tensor]:
        return {key: value.to(device) for key, value in _features(gen, n, (20, 20)).items()}

    first, other = (points(3), points(4)), (points(5), points(7))
    expected = match_many(net, [other])[0]
    assert len(expected["matches"])
    assert not len(match_many(net, [first])[0]["matches"])
    empty, actual = match_many(net, [first, other])
    assert empty["matches"].shape == (0, 2)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.gpu
@pytest.mark.parametrize(("half", "fused"), [(False, False), (True, False), (True, True)])
@torch.inference_mode()
def test_match_many_cuda_equals_the_per_pair_forward(
    monkeypatch: pytest.MonkeyPatch, *, half: bool, fused: bool
) -> None:
    """CUDA (varlen flash attention; `half`: float16 GEMM operands, float32 accumulation; `fused`: `lightglue_ops`):
    the matches of upstream's CUDA forward with its stop and pruning rules, in one run or in runs of a few pairs (the
    L2 budget); on a shuffled copy, every match pairs a point with its copy."""
    net, feats, perm = _cuda_case()
    weights = prepare(net, half=half, fused=fused)
    assert weights.half == half
    assert (weights.ops is not None) == fused
    outs = match_many(net, feats, weights)
    singles = [net({"image0": f0, "image1": f1}) for f0, f1 in feats]
    _check_adaptive(singles)
    for out, single in zip(outs, singles, strict=True):
        assert torch.equal(out["matches"], single["matches"][0])
        torch.testing.assert_close(out["scores"], single["scores"][0], rtol=0, atol=2e-3 if half else 1e-4)
    assert torch.equal(perm[outs[-1]["matches"][:, 1].cpu()], outs[-1]["matches"][:, 0].cpu())
    assert len(outs[-1]["matches"]) > 50
    budget = batched._token_budget(feats[0][0]["keypoints"].device)
    assert len(batched._chunks(feats, list(range(len(feats))), budget)) == 1  # the pairs above went in one run
    monkeypatch.setattr(batched, "_token_budget", lambda _: 64)  # runs of 1-3 pairs
    for out, again in zip(outs, match_many(net, feats, weights), strict=True):
        assert torch.equal(out["matches"], again["matches"])


@pytest.mark.gpu
@torch.inference_mode()
def test_match_many_hacc_agrees_with_float32_accumulation(monkeypatch: pytest.MonkeyPatch) -> None:
    """`hacc` (GEMMs and P V with float16 accumulation): the matches of the float32-accumulation path up to
    near-ties, the same in runs of a few pairs; on the shuffled copy every match pairs a point with its copy."""
    net, feats, perm = _cuda_case()
    refs = match_many(net, feats, prepare(net, half=True, fused=True))
    weights = prepare(net, half=True, fused=True, hacc=True)
    assert weights.gemm is not None
    outs = match_many(net, feats, weights)
    for out, ref in zip(outs, refs, strict=True):
        got = {tuple(m): sc for m, sc in zip(out["matches"].tolist(), out["scores"].tolist(), strict=True)}
        want = {tuple(m): sc for m, sc in zip(ref["matches"].tolist(), ref["scores"].tolist(), strict=True)}
        common = got.keys() & want.keys()
        assert len(common) >= 0.97 * max(len(got), len(want)), (len(common), len(got), len(want))
        assert max((abs(got[m] - want[m]) for m in common), default=0) < 0.02
    assert torch.equal(perm[outs[-1]["matches"][:, 1].cpu()], outs[-1]["matches"][:, 0].cpu())
    assert len(outs[-1]["matches"]) > 50
    monkeypatch.setattr(batched, "_token_budget", lambda _: 64)  # runs of 1-3 pairs (vit_gemm tiles by row count)
    for out, again in zip(outs, match_many(net, feats, weights), strict=True):
        assert torch.equal(out["matches"], again["matches"])
        torch.testing.assert_close(out["scores"], again["scores"], rtol=0, atol=1e-3)


def _cuda_case() -> tuple[LightGlue, list, torch.Tensor]:
    """`_adaptive_case` plus a pair of a point set and its shuffled copy (`perm`), on CUDA."""
    net, feats = _adaptive_case()
    gen = torch.Generator().manual_seed(1)
    f0 = _features(gen, 97, (64, 48))
    perm = torch.randperm(97, generator=gen)
    feats.append((f0, {**f0, "keypoints": f0["keypoints"][:, perm], "descriptors": f0["descriptors"][:, perm]}))
    feats = [({k: v.cuda() for k, v in f0.items()}, {k: v.cuda() for k, v in f1.items()}) for f0, f1 in feats]
    return net.cuda(), feats, perm


@pytest.mark.parametrize("extractor", ["aliked", "disk"])
def test_float16_extractor_keeps_float32_outputs(extractor) -> None:
    """`dtype="float16"` autocasts only the dense network: keypoints and descriptors come out float32 (the matcher's
    and the API's dtype) and are the float32 run's up to half precision."""
    torch.manual_seed(0)
    net = Matcher(Params(extractor, 0.0, 64, 0, cuda_graphs=False)).eval()
    image = torch.rand(1, 3, 64, 96)
    with torch.inference_mode():
        ref = net.extract(image)
        net.extractor.fp16 = True
        out = net.extract(image)  # CPU autocast to float16: the same code path as CUDA
    assert out["keypoints"].dtype == out["descriptors"].dtype == torch.float32
    assert out["keypoints"].shape[1] > 0
    assert ref["descriptors"].shape == out["descriptors"].shape
    # the same detections up to the half-precision maps (random weights: near-equal scores change the score order)
    d = torch.cdist(out["keypoints"][0], ref["keypoints"][0]).min(1).values
    assert (d < 1.0).float().mean() > 0.9, d


@pytest.mark.gpu
def test_disk_split_head_preserves_dense_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check all logits before NMS. On one tile: 128 outputs may take tile 5 or 6, whose sums differ in the last bit."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    from fastforks._optimize import conv_ops  # noqa: PLC0415
    from fastforks.shared import cnn_kernels  # noqa: PLC0415

    monkeypatch.setattr(conv_ops, "tile", lambda *_a, **_k: 3)
    monkeypatch.setattr(conv_ops, "_geometry", functools.lru_cache(conv_ops._geometry.__wrapped__))
    try:
        model = fastforks.load("disk-lightglue", mode="kernels", device="cuda")
    except WeightsError as e:
        pytest.skip(f"disk-lightglue weights not available: {e}")
    head = model._runner.net.extractor.unet.unet.path_up[-1].conv[3]
    weight = torch.cat([head.desc.weight, head.heat.weight])
    whole = torch.nn.Conv2d(*weight.shape[1::-1], weight.shape[2:], padding=head.desc.padding, device="cuda")
    whole.weight.data, whole.bias.data = weight.float(), torch.cat([head.desc.bias, head.heat.bias]).float()
    cnn_kernels.prepare_convs(whole)
    gen = torch.Generator(device="cuda").manual_seed(7)
    with torch.inference_mode():
        for h, w in ((64, 96), (80, 96), (240, 320)):
            x = torch.randn((1, whole.in_channels, h, w), generator=gen, device="cuda", dtype=torch.float16)
            x = x.contiguous(memory_format=torch.channels_last)
            full = cnn_kernels.conv_ep(whole, x)[:, : head.out_channels]
            torch.testing.assert_close(head(x), full, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.usefixtures("graph_lifecycle")
def test_aliked_kernels_graphs_match_eager() -> None:
    """ALIKED's graphed dense maps: matches and `describe` bit-equal to eager at two sizes; release frees them."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    try:
        graphed = fastforks.load("aliked-lightglue", mode="kernels", device="cuda")
        eager = fastforks.load("aliked-lightglue", mode="kernels", device="cuda", cuda_graphs=False)
    except WeightsError as e:
        pytest.skip(f"aliked-lightglue weights not available: {e}")
    assert eager._runner.graphs is None
    gen = torch.Generator().manual_seed(0)
    images = [torch.rand(1, 3, h, w, generator=gen).cuda() for h, w in ((240, 320), (320, 240), (300, 400))]
    keys = ("keypoints1", "keypoints2", "pairs", "scores")
    with torch.inference_mode():
        for i, j in [(0, 1)] * 4 + [(2, 0)] * 3 + [(1, 0)]:
            got, want = graphed._runner(images[i], images[j]), eager._runner(images[i], images[j])
            for k in keys:
                torch.testing.assert_close(got[k], want[k], rtol=0, atol=0, msg=k)
        got, want = graphed._runner.describe(images[2]), eager._runner.describe(images[2])
        for k, v in want.items():
            torch.testing.assert_close(got[k], v, rtol=0, atol=0, msg=k)
    graphs = graphed._runner.graphs
    assert len(graphs.graphs) == 2, f"want one graph per long-side size (failed: {list(graphs._failed)})"
    graphed.release_graphs()
    assert not graphs.graphs


def _mlx_runner(extractor: str, max_keypoints: int, seed: int) -> tuple[Matcher, Any]:
    """A `Matcher` of random weights and batch norm statistics, and its MLX runner (no weight files)."""
    from fastforks.shared.lightglue.mlx import MlxLightGlue  # noqa: PLC0415 - optional MLX

    torch.manual_seed(seed)
    net = Matcher(Params(extractor, 0.2 if extractor == "aliked" else 0.0, max_keypoints, 0, cuda_graphs=False)).eval()
    gen = torch.Generator().manual_seed(seed)
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            assert m.running_mean is not None
            assert m.running_var is not None
            m.running_mean.copy_(torch.randn(m.num_features, generator=gen) * 0.1)
            m.running_var.copy_(torch.rand(m.num_features, generator=gen) + 0.5)
    net.requires_grad_(requires_grad=False)
    reference = copy.deepcopy(net)
    if extractor == "aliked":
        from fastforks.shared.aliked.mlx import MlxAliked  # noqa: PLC0415 - optional MLX

        extractor_net = MlxAliked(net.extractor)
    else:
        import mlx.core as mx  # noqa: PLC0415 - optional MLX

        from fastforks.matching.models.lightglue.mlx_net import MlxDisk  # noqa: PLC0415 - optional MLX

        extractor_net = MlxDisk(net.extractor.state_dict(), mx.float32)
    from types import SimpleNamespace  # noqa: PLC0415

    from fastforks.matching.models.lightglue.mlx import MlxPortable  # noqa: PLC0415 - optional MLX

    runner = MlxPortable.__new__(MlxPortable)
    runner.ctx = SimpleNamespace(params=net.params)  # ty: ignore[invalid-assignment]
    runner._extractor = extractor_net
    runner._glue = MlxLightGlue(net.matcher)
    return reference, runner


def _described(f: Any) -> dict[str, torch.Tensor]:
    """`Matcher.extract`'s dictionary of an array runner's `describe` result."""
    kpts, desc, size = f
    return {
        "keypoints": torch.from_numpy(kpts)[None],
        "descriptors": torch.from_numpy(np.asarray(desc))[None],
        "image_size": torch.from_numpy(size)[None],
    }


def _out(d: dict[str, Any]) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(np.asarray(v)) for k, v in d.items()}


@pytest.mark.mlx
@pytest.mark.parametrize(
    ("extractor", "size", "max_keypoints"),
    [
        ("aliked", (96, 128), 4096),  # every keypoint above the threshold, in map order
        ("aliked", (110, 150), 40),  # padded to multiples of 32; the best `max_keypoints` by score
        ("disk", (96, 128), 4096),
        ("disk", (110, 150), 40),  # padded to multiples of 16; upstream's top-n rule
    ],
)
def test_mlx_features_match_module(extractor: str, size: tuple[int, int], max_keypoints: int) -> None:
    """The MLX extractors (ALIKED, DISK with descriptors at the keypoints):
    `extract`'s keypoints and descriptors, through `describe`."""
    if not pytest.importorskip("mlx.core").metal.is_available():
        pytest.skip("needs Apple Metal")
    net, runner = _mlx_runner(extractor, max_keypoints, seed=3)
    image = torch.rand(1, 3, *size, generator=torch.Generator().manual_seed(5))
    with torch.inference_mode():
        want = net.extract(image)
        got = _described(runner.describe(image.numpy()))
    assert want["keypoints"].shape[1] >= min(max_keypoints, 100) - 1  # DISK's rule drops one at the limit
    torch.testing.assert_close(got["keypoints"], want["keypoints"], atol=2e-4, rtol=0)
    torch.testing.assert_close(got["image_size"], want["image_size"])
    # random weights give nearly parallel descriptors (ALIKED's differ by 0.003): compare them with their mean removed
    mean = want["descriptors"].mean(dim=1, keepdim=True)
    assert float((want["descriptors"] - mean).abs().max()) > 0.002
    torch.testing.assert_close(got["descriptors"] - mean, want["descriptors"] - mean, atol=2e-5, rtol=0)


@pytest.mark.mlx
@pytest.mark.parametrize("extractor", ["aliked", "disk"])
def test_mlx_runner_matches_module(extractor: str) -> None:
    """The MLX runner's call, and `match` of its `describe` results, against the PyTorch matcher."""
    if not pytest.importorskip("mlx.core").metal.is_available():
        pytest.skip("needs Apple Metal")
    net, runner = _mlx_runner(extractor, 300, seed=4)
    for conf in (net.matcher.conf, runner._glue.conf):
        conf.filter_threshold = 0.0  # random weights give tiny scores: every mutual nearest neighbour counts
    gen = torch.Generator().manual_seed(6)
    image1, image2 = torch.rand(1, 3, 96, 128, generator=gen), torch.rand(1, 3, 110, 150, generator=gen)
    with torch.inference_mode():
        want = net(image1, image2)
        a, b = image1.numpy(), image2.numpy()
        got = _out(runner(a, b))
        lazy = _out(runner.match(a, b, (runner.describe(a), runner.describe(b))))
    # ALIKED's random-weight descriptors are too alike for more than a pair (its features: the test above)
    assert len(want["pairs"]) >= (10 if extractor == "disk" else 1)
    for out in (got, lazy):
        for name in ("keypoints1", "keypoints2"):
            torch.testing.assert_close(out[name], want[name], atol=2e-4, rtol=0)
        assert torch.equal(out["pairs"], want["pairs"])
        torch.testing.assert_close(out["scores"], want["scores"], atol=1e-4, rtol=0)


@pytest.mark.gpu
@pytest.mark.parametrize(("m", "n"), [(1, 1), (5, 37), (130, 33), (1000, 777), (4096, 2001)])
def test_fused_assignment_matches_filter_matches(m: int, n: int) -> None:
    """`dual_softmax.assignment_matches`: upstream's matches, scores to float rounding."""
    import torch.nn.functional as F  # noqa: PLC0415

    from fastforks.kernels import dual_softmax  # noqa: PLC0415
    from fastforks.shared.lightglue.net.lightglue import filter_matches, sigmoid_log_double_softmax  # noqa: PLC0415

    torch.manual_seed(0)
    sim = torch.randn(1, m, n, device="cuda") * 3
    k = min(m, n) // 2
    sim[0, torch.arange(k), torch.arange(k)] += 12  # mutual matches
    z0, z1 = torch.randn(1, m, 1, device="cuda"), torch.randn(1, n, 1, device="cuda")
    want = filter_matches(sigmoid_log_double_softmax(sim, z0, z1), 0.1)
    got = dual_softmax.assignment_matches(sim[0], F.logsigmoid(z0[0, :, 0]), F.logsigmoid(z1[0, :, 0]), 0.1)
    torch.testing.assert_close(got[0], want[0][0], rtol=0, atol=0)
    torch.testing.assert_close(got[1], want[1][0], rtol=0, atol=0)
    torch.testing.assert_close(got[2], want[2][0], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(got[3], want[3][0], rtol=1e-5, atol=1e-6)


@pytest.mark.gpu
@pytest.mark.parametrize(("m", "n"), [(1, 1), (1, 37), (31, 1), (128, 99), (2048, 2048), (4096, 2001)])
@torch.inference_mode()
def test_buffered_assignment(m: int, n: int) -> None:
    """The two scratch matrices preserve both match directions, even at exact ties and threshold boundaries."""
    from fastforks.shared.lightglue.assignment import buffered  # noqa: PLC0415
    from fastforks.shared.lightglue.net.lightglue import MatchAssignment, filter_matches  # noqa: PLC0415

    torch.manual_seed(7)
    head = MatchAssignment(96).eval().cuda()
    a, b = (torch.randn(2, k, 96, device="cuda") for k in (m, n))
    a[0].zero_()
    b[0].zero_()
    k = min(m, n)
    b[1, :k] = a[1, :k]
    saved = a.clone(), b.clone()
    scores = head(a, b)[0]
    for threshold in (0.0, float(scores[0, 0, 0].exp())):
        expected = filter_matches(scores, threshold)
        actual = buffered(head, a, b, threshold)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close((a, b), saved, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("pack", [False, True])
@torch.inference_mode()
def test_match_pairs_owns_keypoints(monkeypatch: pytest.MonkeyPatch, *, pack: bool) -> None:
    """Changing one result cannot corrupt a later pair that reuses the same features."""
    try:
        model = fastforks.load("disk-lightglue", mode="kernels", device="cuda", long_side=192, pack_pairs=pack)
    except WeightsError as e:
        pytest.skip(f"disk-lightglue weights not available: {e}")
    gen = torch.Generator().manual_seed(7)
    a = torch.rand(3, 144, 192, generator=gen).cuda()
    b = a.roll(3, dims=2)
    single = model(a, b)
    assert len(single.pairs)
    runner = model._runner
    assert runner.matches_many is pack
    calls = []
    describe = runner.describe

    def counted(image: torch.Tensor) -> object:
        calls.append(image.shape)
        return describe(image)

    monkeypatch.setattr(runner, "describe", counted)
    results = model.match_pairs([a, b], [(0, 1), (0, 1)])
    first = next(results)
    first.keypoints1.zero_()
    first.keypoints2.zero_()
    second = next(results)
    assert len(calls) == 2
    for key in ("keypoints1", "keypoints2") if pack else ("keypoints1", "keypoints2", "pairs", "scores"):
        torch.testing.assert_close(getattr(second, key), getattr(single, key), atol=0, rtol=0)
