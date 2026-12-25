"""RoMa v1: the card, the conversion of the normalised warp to image2 pixels, the local correlation, the soft-argmax."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from fastforks import matching
from fastforks._core import registry
from fastforks.kernels import romav2
from fastforks.matching._pairs import PairCache
from fastforks.matching.models.romav1 import model as family
from fastforks.matching.models.romav1.net.local_correlation import local_correlation
from fastforks.matching.models.romav1.net.roma import ConvRefiner, cls_to_flow_refine, grid


def test_card() -> None:
    cards = {v.id: (c, v) for c, v in registry.cards("matching").values() if c.family == "romav1"}
    assert sorted(cards) == ["romav1"]
    card, variant = cards["romav1"]
    assert dict(card.options) == {"coarse_size": 560, "fine_size": 864}  # upstream roma_outdoor defaults
    assert [w.name for w in variant.weights] == ["roma_outdoor.pth", "dinov2_vitl14_pretrain.pth"]
    assert "romav1" in matching.list_models()


class _Identity(torch.nn.Module):
    """The identity warp (every pixel to the same normalised place) at the last size, certainty 0.25."""

    def forward(self, a: torch.Tensor, _b: torch.Tensor, a_hi: torch.Tensor | None, _bh: object) -> tuple:
        b, _, h, w = (a if a_hi is None else a_hi).shape
        return grid(b, h, w, a.device), torch.full((b, h, w), 0.25)


@pytest.mark.parametrize(("coarse", "fine"), [(28, 0), (14, 32)])
def test_warp_in_image2_pixels(coarse: int, fine: int) -> None:
    """Pixel centres of image1 (32 x 32) land on the same relative place of image2 (48 x 64)."""
    out = family.forward(_Identity(), torch.rand(2, 3, 32, 32), torch.rand(2, 3, 48, 64), family.Params(coarse, fine))
    assert out["warp"].shape == (2, 2, 32, 32)
    torch.testing.assert_close(out["certainty"], torch.full((2, 32, 32), 0.25))
    ys, xs = torch.meshgrid(torch.arange(32.0), torch.arange(32.0), indexing="ij")
    want = torch.stack(((xs + 0.5) * 64 / 32 - 0.5, (ys + 0.5) * 48 / 32 - 0.5))
    inner = (slice(None), slice(2, -2), slice(2, -2))  # 28 -> 32: bilinear of a linear map, exact off the border
    torch.testing.assert_close(out["warp"][0][inner], want[inner], rtol=0, atol=1e-4)


def test_sizes_must_be_multiples() -> None:
    with pytest.raises(ValueError, match="multiple of 14"):
        matching.load("romav1", device="cpu", coarse_size=100)


def _upstream_local_correlation(f0: torch.Tensor, f1: torch.Tensor, r: int, warp: torch.Tensor) -> torch.Tensor:
    """Upstream `shitty_native_torch_local_corr`: one grid_sample of all window coordinates."""
    b, c, h, w = f0.shape
    k = (2 * r + 1) ** 2
    wy, wx = torch.meshgrid(
        torch.linspace(-2 * r / h, 2 * r / h, 2 * r + 1),
        torch.linspace(-2 * r / w, 2 * r / w, 2 * r + 1),
        indexing="ij",
    )
    window = torch.stack((wx, wy), dim=-1).reshape(1, k, 2)
    coords = (warp[:, :, :, None] + window[:, None, None]).reshape(b, h, w * k, 2)
    feat = F.grid_sample(f1, coords, padding_mode="zeros", align_corners=False).reshape(b, c, h, w, k)
    return (f0[..., None] / c**0.5 * feat).sum(dim=1).permute(0, 3, 1, 2)


def test_local_correlation_matches_upstream() -> None:
    torch.manual_seed(0)
    f0, f1 = torch.randn(2, 8, 9, 11), torch.randn(2, 8, 9, 11)
    warp = grid(2, 9, 11, torch.device("cpu")).permute(0, 2, 3, 1) + torch.randn(2, 9, 11, 2) / 3
    got = local_correlation(f0, f1, 2, warp)
    torch.testing.assert_close(got, _upstream_local_correlation(f0, f1, 2, warp), rtol=0, atol=1e-5)


def test_soft_argmax_of_a_peak_is_its_anchor() -> None:
    """A single dominant class gives (almost) its anchor; the neighbour probabilities pull it slightly."""
    cls = torch.full((1, 16, 1, 1), -30.0)
    cls[0, 5] = 30.0  # anchor (x 1, y 1) of the 4 x 4 grid: (-0.25, -0.25)
    flow = cls_to_flow_refine(cls)
    torch.testing.assert_close(flow[0, 0, 0], torch.tensor([-0.25, -0.25]), rtol=0, atol=1e-6)


@pytest.mark.gpu
@pytest.mark.parametrize(("channels", "radius"), [(256, 2), (512, 3), (512, 7)])
def test_cuda_refiner_correlation(channels: int, radius: int) -> None:
    from fastforks.kernels.romav2 import correlate_roma1  # noqa: PLC0415

    left, right = torch.randn(2, 2, channels, 7, 11, device="cuda", dtype=torch.float16)
    warp = torch.rand(2, 7, 11, 2, device="cuda") * 3 - 1.5
    with torch.autocast("cuda", dtype=torch.float16):
        expected = local_correlation(left, right, radius, warp)
        actual = correlate_roma1(left, right, radius, warp)
    torch.testing.assert_close(actual, expected, rtol=3e-5, atol=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize(("c", "radius"), [*romav2.REFINER_INPUT, (64, None), (12, None), (9, None)])
def test_refiner_input_in_one_pass(c: int, radius: int | None) -> None:
    """The kernels' refiner input (RoMa v1 and v2) is the portable one, also for warps over and beyond the border."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    torch.manual_seed(0)
    b, h, w = 2, 9, 13
    maps = torch.randn(2, b, h, w, -(-c // 8) * 8, device="cuda", dtype=torch.float16)[..., :c]
    warp = grid(b, h, w, torch.device("cuda")).permute(0, 2, 3, 1) + torch.randn(b, h, w, 2, device="cuda") / 2
    warp[0, 0, 0] = torch.tensor([1e9, -1e9])
    emb = torch.randn(b, 5, h, w, device="cuda", dtype=torch.float16)
    refiner = ConvRefiner(8, 5, radius, hidden_blocks=0)
    refiner.pad = -(2 * c + 5 + (2 * radius + 1) ** 2 if radius else 2 * c + 5) % 8  # as `pad_refiner_width`
    x, y = maps.permute(0, 1, 4, 2, 3)
    if (c, radius) in romav2.LOCAL_CORR:  # RoMa v2 scales in fp32
        x, y = x.float(), y.float()
    with torch.autocast("cuda", dtype=torch.float16):
        want = refiner.input(x, y, warp, emb).half()
    got = romav2.refiner_input(maps[0], maps[1], warp, emb, radius, want.shape[1])
    assert got.is_contiguous(memory_format=torch.channels_last)
    assert torch.equal(got[:, :c], want[:, :c])
    assert torch.equal(got[:, 2 * c : 2 * c + 5], emb)
    torch.testing.assert_close(got, want, rtol=1e-3, atol=1e-4)  # one fp16 rounding


def test_padded_refiner_width_is_exact() -> None:
    """Zero channels pad the refiner to a multiple of 8 without changing its output (cuDNN pads odd widths per call)."""
    torch.manual_seed(0)
    refiner = ConvRefiner(2 * 6 + 5, 5, None, hidden_blocks=2).eval()  # width 17
    for m in refiner.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.normal_()
            m.running_var.uniform_(0.5, 2)
    for m in list(refiner.modules()):
        if isinstance(m, torch.nn.Sequential):
            family._fold(m)
    x, y = torch.randn(2, 6, 8, 8), torch.randn(2, 6, 8, 8)
    warp = torch.rand(2, 2, 8, 8) * 2 - 1
    want = refiner(x, y, warp, 1.0)
    family.pad_refiner_width(refiner)
    assert refiner.pad == 7
    assert refiner.block1[0].in_channels == 24
    got = refiner(x, y, warp, 1.0)
    for a, b in zip(want, got, strict=True):
        torch.testing.assert_close(b, a, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(("budget", "apart"), [(0, False), (1_000_000, False), (1_000_000, True)])
@torch.inference_mode()
def test_roma_features_are_reused_within_the_budget(monkeypatch, budget: int, *, apart: bool) -> None:
    monkeypatch.setattr(family.Portable, "apart", apart)
    batches = []

    class Encoder(torch.nn.Module):
        def forward(self, x):
            batches.append(x.shape[0])
            return {1: x, 16: x[:, :2].tanh()}

    class Network(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = Encoder()

        def pyramid(self, x, *_):
            return self.encoder(x)

        def features(self, x, *_):
            f = self.pyramid(x)
            return {s: m[:1] for s, m in f.items()}, {s: m[1:] for s, m in f.items()}

        def forward(self, a, b, _a_hi, _b_hi):
            first, second = self.features(torch.cat([a, b]))
            return first.pop(16) - second.pop(16), second.pop(1)[:, 0].sigmoid()

    runner = family.Portable.__new__(family.Portable)
    runner.ctx = SimpleNamespace(params=family.Params(coarse_size=28, fine_size=0))
    runner.net = Network()
    images = [torch.rand(1, 3, 32, w) for w in (40, 48, 56)]
    pairs = [(0, 1), (1, 2), (2, 0), (2, 1), (1, 1)]
    expected = [runner(images[a], images[b]) for a, b in pairs]
    batches.clear()
    cache = PairCache(pairs, budget)
    for i, (a, b) in enumerate(pairs):
        first = cache.get(a, lambda index=a: runner.describe(images[index]))
        second = cache.get(b, lambda index=b: runner.describe(images[index]))
        result = runner.match_cached(images[a], images[b], (first, second), cache, (a, b))
        torch.testing.assert_close(result, expected[i], rtol=0, atol=0)
        cache.done((a, b))
        assert cache.bytes <= budget
    assert cache.bytes == 0
    assert batches == ([1] * 3 if apart else [2] * (2 if budget else len(pairs)))
    assert "features" not in vars(runner.net)
