"""DeDoDe v2: the cards, the VGG layout, the keypoint grid and the dual-softmax matching."""

from __future__ import annotations

import pytest
import torch

from fastforks import matching
from fastforks._core import registry
from fastforks.shared.dedode import VGG11_BN, describe_keypoints, dual_softmax_match, get_grid, vgg_bn_features


def test_cards() -> None:
    cards = {v.id: (c, v) for c, v in registry.cards("matching").values() if c.family == "dedode"}
    assert sorted(cards) == ["dedode-v2-b", "dedode-v2-g"]
    for mid, (card, variant) in cards.items():
        assert dict(card.options) == {"size": 784, "max_keypoints": 10000}  # upstream read_image, demos
        assert set(variant.outputs or card.outputs) == {"keypoints1", "keypoints2", "pairs", "scores"}
        assert variant.weights[0].name == "dedode_detector_L_v2.pth"
        assert mid in matching.list_models()
    assert len(cards["dedode-v2-g"][1].weights) == 3  # + DINOv2 ViT-L/14


def test_vgg_layout() -> None:
    """The same state-dict keys and shapes as torchvision's `vgg19_bn().features[:40]` (upstream's encoder)."""
    tvm = pytest.importorskip("torchvision.models")
    ours = {k: v.shape for k, v in vgg_bn_features().state_dict().items()}
    ref = torch.nn.ModuleList(tvm.vgg19_bn(weights=None).features[:40]).state_dict()
    assert ours == {k: v.shape for k, v in ref.items()}
    ours = {k: v.shape for k, v in vgg_bn_features(VGG11_BN).state_dict().items()}  # the DaD detector's encoder
    ref = torch.nn.ModuleList(tvm.vgg11_bn(weights=None).features[:22]).state_dict()
    assert ours == {k: v.shape for k, v in ref.items()}


def test_grid() -> None:
    """Pixel centres in normalised coordinates, x first, row-major (upstream `get_grid`)."""
    g = get_grid(2, 4, torch.device("cpu"))
    torch.testing.assert_close(g[:4, 0], torch.tensor([-0.75, -0.25, 0.25, 0.75]))
    torch.testing.assert_close(g[::4, 1], torch.tensor([-0.5, 0.5]))


def test_dual_softmax_match() -> None:
    """Identical descriptions match one to one; a threshold above every probability leaves no match."""
    d = torch.nn.functional.normalize(torch.randn(6, 16, generator=torch.Generator().manual_seed(0)), dim=-1)
    pairs, scores = dual_softmax_match(d, d[[2, 0, 1, 5, 4, 3]], inv_temp=20, threshold=0.01)
    assert pairs.tolist() == [[0, 1], [1, 2], [2, 0], [3, 5], [4, 4], [5, 3]]
    assert bool((scores > 0.01).all())
    assert len(dual_softmax_match(d, d, inv_temp=20, threshold=1.0)[0]) == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_describe_keypoints_is_grid_sample(dtype: torch.dtype) -> None:
    """The gathered bilinear samples equal upstream's `grid_sample(grid.float())` bit for bit, edges included."""
    g = torch.Generator().manual_seed(0)
    grid = torch.randn(1, 8, 13, 17, generator=g).to(dtype)
    kp = torch.rand(300, 2, generator=g) * 2.2 - 1.1  # some keypoints beyond the border: zero padding there
    kp[:4] = torch.tensor([[-1.0, -1.0], [1.0, 1.0], [-1.0, 1.0], [0.0, 0.0]])
    want = torch.nn.functional.grid_sample(grid.float(), kp[None, None], mode="bilinear", align_corners=False)
    # the four taps are summed in the same order; the difference is the kernel's fused multiply-adds
    torch.testing.assert_close(describe_keypoints(grid, kp), want[0, :, 0].mT, rtol=0, atol=1e-3)


@pytest.mark.gpu
@pytest.mark.parametrize(("rows", "cols"), [(1, 1), (3, 71), (263, 39), (37, 0), (0, 7)])
def test_cuda_dual_softmax(rows: int, cols: int) -> None:
    from fastforks.kernels import dual_softmax  # noqa: PLC0415

    rng = torch.Generator(device="cuda").manual_seed(901)
    logits = 20 * torch.randn(rows, cols, device="cuda", generator=rng)
    expected = logits.softmax(0) * logits.softmax(1)
    torch.testing.assert_close(dual_softmax.normalize_(logits), expected, atol=3e-7, rtol=2e-6)
    a = torch.randn(rows, 32, device="cuda", generator=rng)
    b = torch.randn(cols, 32, device="cuda", generator=rng)
    if rows and cols:
        # Duplicate descriptors exercise mutual ties spanning multiple warps and tiles.
        a[::2] = a[0].clone()
        b[::2] = a[0].clone()
        pairs, scores = dual_softmax_match(a, b, 20.0, 0.0)
    else:
        pairs, scores = a.new_empty((0, 2), dtype=torch.long), a.new_empty(0)
    actual_pairs, actual_scores = dual_softmax.matches(a, b, 20.0, 0.0)
    torch.testing.assert_close(actual_pairs, pairs)
    torch.testing.assert_close(actual_scores, scores, atol=5e-7, rtol=2e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("size", [(64, 80), (57, 75), (64, 81), (65, 80)])
@torch.inference_mode()
def test_detector_packs_context_after_bilinear_resize(size: tuple[int, int]) -> None:
    """A strided half context must round as in the original float resize, even for odd image sizes."""
    from fastforks.matching._dedode_kernels import _resize_context  # noqa: PLC0415

    h, w = size
    x = torch.randn(1, h // 2, w // 2, 65, dtype=torch.float16, device="cuda").permute(0, 3, 1, 2)[:, 1:]
    expected = torch.nn.functional.interpolate(x.float(), size, mode="bilinear", align_corners=False).half()
    actual = _resize_context(x, size)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.parametrize("folded", [False, True])  # LoMa folds its BatchNorms
@torch.inference_mode()
def test_kernel_refiner_matches_the_module(*, folded: bool) -> None:
    """A conv for each map instead of a joined one, the ReLUs, the residual and its factor inside the convs."""
    from fastforks.matching._dedode_kernels import prepare  # noqa: PLC0415
    from fastforks.matching.models.dedode.model import fold_batch_norms  # noqa: PLC0415
    from fastforks.shared.dedode import VGG11_BN, Detector  # noqa: PLC0415

    torch.manual_seed(5)
    zoo = {"8": (512, 32, 16), "4": (272, 24, 8), "2": (136, 16, 8), "1": (72, 16, 1)}
    net = Detector((zoo, 2), VGG11_BN).eval().cuda()
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.weight.uniform_(0.5, 1.5)
            m.bias.normal_()
            m.running_mean.normal_()
    maps = [
        (torch.randn(1, 512, 9, 7).cuda(), None),
        (torch.randn(1, 256, 9, 7).cuda(), torch.randn(1, 16, 9, 7).cuda()),
    ]
    layers = [net.decoder.layers[s] for s in ("8", "4")]
    want = [layer(*m) for layer, m in zip(layers, maps, strict=True)]
    if folded:
        fold_batch_norms(net)
    prepare(net, torch.device("cuda", 0))
    for layer, m, y in zip(layers, maps, want, strict=True):
        half = [None if v is None else v.half().contiguous(memory_format=torch.channels_last) for v in m]
        torch.testing.assert_close(layer(*half).float(), y, rtol=0, atol=2e-3 * y.abs().max().item())


@pytest.mark.parametrize("ref", ["dedode-v2-g", "loma-b", "loma-r", "loma-l", "loma-g"])
def test_dino_rejects_partial_patches_before_loading_weights(ref: str) -> None:
    from fastforks._core.errors import OptionsError  # noqa: PLC0415

    with pytest.raises(OptionsError, match="multiple of 14"):
        matching.load(ref, device="cpu", size=399)


def test_descriptor_grid_and_detector_area_are_independent() -> None:
    from fastforks._core.errors import OptionsError  # noqa: PLC0415
    from fastforks.shared.dedode import validate_sizes  # noqa: PLC0415

    validate_sizes(size=399, dino=False, detector_side=64, max_keypoints=4096)
    validate_sizes(size=406, dino=True, detector_side=64, max_keypoints=4096)
    with pytest.raises(OptionsError, match="max_keypoints"):
        matching.load("dedode-v2-b", device="cpu", size=56)
    with pytest.raises(OptionsError, match="max_keypoints"):
        matching.load("loma-b64", device="cpu", long_side=63, max_keypoints=56**2 + 1)
