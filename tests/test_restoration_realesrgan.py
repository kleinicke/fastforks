"""Real-ESRGAN: the card's variants, the network on random weights, x2 padding, ComfyUI tiling, export."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from fastforks import restoration
from fastforks._core import registry
from fastforks._core.bench import synthetic_image
from fastforks._core.errors import InputError
from fastforks.restoration._api import _ramp, _starts
from fastforks.restoration.models.realesrgan.net import RRDBNet

if TYPE_CHECKING:
    from pathlib import Path

VARIANTS = {"realesrgan-x4plus": (4, 23), "realesrgan-x2plus": (2, 23), "realesrgan-x4plus-anime-6b": (4, 6)}


def test_card_variants() -> None:
    cards = {v.id: (c, v) for c, v in registry.cards("restoration").values() if c.family == "realesrgan"}
    assert sorted(cards) == sorted(VARIANTS)
    for vid, (scale, blocks) in VARIANTS.items():
        card, variant = cards[vid]
        p = {**card.params, **variant.params}
        assert (p["scale"], p["num_block"]) == (scale, blocks), vid


def _load(tmp: Path, ref: str) -> restoration.RestorationModel:
    """`ref` with random weights in the releases' format (`params_ema`)."""
    scale, blocks = VARIANTS[ref]
    torch.manual_seed(0)
    net = RRDBNet(num_in_ch=3, num_out_ch=3, scale=scale, num_feat=64, num_block=blocks, num_grow_ch=32)
    path = tmp / f"{ref}.pth"
    torch.save({"params_ema": net.state_dict()}, path)
    return restoration.load(ref, weights=path, device="cpu", dtype="float32")


@pytest.fixture(scope="module")
def anime(tmp_path_factory: pytest.TempPathFactory) -> restoration.RestorationModel:
    return _load(tmp_path_factory.mktemp("realesrgan"), "realesrgan-x4plus-anime-6b")


@pytest.mark.slow
def test_x2_odd_size_is_padded_and_exports(tmp_path: Path) -> None:
    x2 = _load(tmp_path, "realesrgan-x2plus")
    img = synthetic_image(23, 31, torch.device("cpu"))  # reflect-padded to 24 x 32 (pixel unshuffle), cropped again
    out = x2(img).image
    assert out.shape == (1, 3, 46, 62)
    assert 0 <= out.min() <= out.max() <= 1
    with torch.inference_mode():
        exported = x2.module()(img)
    torch.testing.assert_close(exported, out, rtol=0, atol=1e-5)


def test_tiles_blend_to_the_one_pass_size(anime: restoration.RestorationModel) -> None:
    img = synthetic_image(41, 70, torch.device("cpu"))
    whole = anime(img).image
    tiled = anime(img, tile=40).image  # 2 x 5 tiles of at most 40 px, overlapping by 32
    assert tiled.shape == whole.shape == (1, 3, 164, 280)
    assert torch.equal(anime(img, tile=70).image, whole)  # fits in one tile: one pass
    seams = (tiled - whole).abs()
    assert seams.mean() < 0.05  # the same image away from the tile borders


def test_tile_starts_and_ramps_match_comfyui() -> None:
    # comfy.utils.tiled_scale_multidim: range(0, n - overlap, tile - overlap), clamped to n - overlap; feather ramps
    assert _starts(100, 512) == [0]
    assert _starts(1000, 512) == [0, 480, 960]
    assert _starts(600, 512) == [0, 480]
    r = _ramp(8, 3, torch.device("cpu"))
    torch.testing.assert_close(r, torch.tensor([1 / 3, 2 / 3, 1, 1, 1, 1, 2 / 3, 1 / 3]))


@pytest.mark.parametrize("tile", [0, 32, 40.0, True])
def test_bad_tile_is_rejected(anime: restoration.RestorationModel, tile: object) -> None:
    with pytest.raises(InputError, match="tile"):
        anime(synthetic_image(8, 8, torch.device("cpu")), tile=tile)


def test_out_of_memory_in_one_pass_suggests_tile(
    anime: restoration.RestorationModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    def oom(*_a: object, **_k: object) -> None:
        msg = "CUDA out of memory"
        raise torch.OutOfMemoryError(msg)

    monkeypatch.setattr(anime, "_run", oom)
    img = synthetic_image(64, 64, torch.device("cpu"))
    with pytest.raises(torch.OutOfMemoryError, match=r"tile=512"):
        anime(img)
    with pytest.raises(torch.OutOfMemoryError) as tiled:
        anime(img, tile=64)
    assert str(tiled.value) == "CUDA out of memory"  # no tile advice for a call in tiles


@pytest.mark.gpu
def test_packed_dense_block_matches_concatenation() -> None:
    from fastforks._core.patch import override  # noqa: PLC0415
    from fastforks.kernels import cudnn_hacc  # noqa: PLC0415
    from fastforks.restoration.models.realesrgan.model import _dense  # noqa: PLC0415
    from fastforks.restoration.models.realesrgan.net.rrdbnet_arch import ResidualDenseBlock  # noqa: PLC0415

    torch.manual_seed(41)
    m = ResidualDenseBlock(32, 16).cuda().half().to(memory_format=torch.channels_last)
    for conv in (m.conv1, m.conv2, m.conv3, m.conv4, m.conv5):
        override(conv, cudnn_hacc.module_conv)
    x = torch.randn(2, 32, 11, 13, device="cuda", dtype=torch.float16).to(memory_format=torch.channels_last)
    with torch.inference_mode():
        want = m(x)
        got = _dense(m, x)
    torch.testing.assert_close(got, want, rtol=0.002, atol=0.0005)


@pytest.mark.gpu
def test_bound_growth_reuses_slices_with_changing_weights() -> None:
    from fastforks.kernels import sr_conv  # noqa: PLC0415

    torch.manual_seed(17)
    packed = torch.randn(2, 64, 13, 19, dtype=torch.float16, device="cuda").to(memory_format=torch.channels_last)
    x, out = packed[:, :32], packed[:, 32:48]
    saved = packed.clone()
    lib = sr_conv.load(x.device)
    launch = lib.bind_leaky(x, out)
    for _ in range(3):
        weight = torch.randn(16, 32, 3, 3, dtype=x.dtype, device=x.device).to(memory_format=torch.channels_last)
        bias = torch.randn(16, dtype=x.dtype, device=x.device)
        want = lib.conv(x, weight, bias, torch.empty_like(out, memory_format=torch.channels_last))
        launch(weight, bias)
        assert torch.equal(out, want)
        assert torch.equal(x, saved[:, :32])
        assert torch.equal(packed[:, 48:], saved[:, 48:])


@pytest.mark.gpu
def test_sr_conv_rejects_mismatched_operands() -> None:
    from fastforks.kernels import sr_conv  # noqa: PLC0415

    x = torch.zeros(1, 16, 9, 9, device="cuda", dtype=torch.float16).to(memory_format=torch.channels_last)
    lib = sr_conv.load(x.device)
    out = torch.empty_like(x)
    w = x.new_zeros((16, 16, 3, 3)).to(memory_format=torch.channels_last)
    b = x.new_zeros(16)
    launch = lib.bind_leaky(x, out)
    with pytest.raises(ValueError, match="fp16"):
        launch(w.bfloat16(), b)
    with pytest.raises(ValueError, match="bias"):
        launch(w, b.cpu())
    with pytest.raises(ValueError, match="fp16"):
        lib.bind_leaky(x, out.bfloat16())
    with pytest.raises(ValueError, match="fp16"):
        lib.conv(x.bfloat16(), w, b, out)
    with pytest.raises(ValueError, match="unsupported"):
        lib.conv(x, w, b, out, residual=x[:, :8])
    with pytest.raises(ValueError, match="unsupported"):
        lib.conv(x, w, b, out, residual=x, outer=x[:, :8])


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("k", "side", "slope"),
    [(32, 16, 0.2), (32, 128, 0.2), (64, 16, 0.2), (64, 128, 0.2), (128, 16, 0.2), (256, 128, 0.2), (64, 128, 0.0)],
)
def test_sr_conv_matches_conv_leaky(k: int, side: int, slope: float) -> None:
    """`leaky(conv(x) + bias, slope)` at 32 to 256 output channels; slope 0 is InSPyReNet's ReLU."""
    import torch.nn.functional as F  # noqa: PLC0415

    from fastforks.kernels import sr_conv  # noqa: PLC0415

    torch.manual_seed(k + side)
    cl = torch.channels_last
    x = torch.randn(1, 64, side, side, device="cuda", dtype=torch.float16).to(memory_format=cl)
    weight = (torch.randn(k, 64, 3, 3, device="cuda") / 24).half().to(memory_format=cl)
    bias = torch.randn(k, device="cuda", dtype=torch.float16)
    out = torch.empty((1, k, side, side), device="cuda", dtype=torch.float16, memory_format=cl)
    got = sr_conv.load(x.device).conv(x, weight, bias, out, scale=slope)
    want = F.leaky_relu(F.conv2d(x.float(), weight.float(), bias.float(), padding=1), slope)
    torch.testing.assert_close(got.float(), want, rtol=0.01, atol=0.01)


@pytest.mark.gpu
@pytest.mark.parametrize(("c", "k", "side"), [(64, 64, 16), (64, 64, 128), (32, 48, 37), (64, 128, 128)])
def test_sr_conv_prelu_matches_conv_prelu(c: int, k: int, side: int) -> None:
    """The PReLU epilogue (SRVGGNetCompact) computes `prelu(conv(x) + bias, slopes)` with per-channel slopes."""
    import torch.nn.functional as F  # noqa: PLC0415

    from fastforks.kernels import sr_conv  # noqa: PLC0415

    torch.manual_seed(c + k + side)
    cl = torch.channels_last
    x = torch.randn(2, c, side, side, device="cuda", dtype=torch.float16).to(memory_format=cl)
    weight = (torch.randn(k, c, 3, 3, device="cuda") / 24).half().to(memory_format=cl)
    bias = torch.randn(k, device="cuda", dtype=torch.float16)
    slopes = torch.rand(k, device="cuda", dtype=torch.float16) - 0.25
    out = torch.empty((2, k, side, side), device="cuda", dtype=torch.float16, memory_format=cl)
    got = sr_conv.load(x.device).conv(x, weight, bias, out, prelu=slopes)
    want = F.prelu(F.conv2d(x.float(), weight.float(), bias.float(), padding=1), slopes.float())
    torch.testing.assert_close(got.float(), want, rtol=0.01, atol=0.01)


def test_bounded_upsample_blends_exactly_at_stripe_edges(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastforks.restoration.models.realesrgan import model  # noqa: PLC0415

    torch.manual_seed(12)
    m = RRDBNet(3, 3, scale=4, num_feat=8, num_block=1, num_grow_ch=4)
    feature = torch.randn(2, 8, 13, 11)
    monkeypatch.setattr(model, "_TAIL_TILE_BYTES", 3 * 2 * 8 * 16 * 11 * feature.element_size())
    with torch.inference_mode():
        want = model._upsample(m, feature)
        got = model._upsample_stripes(m, feature)
    torch.testing.assert_close(got, want, rtol=0, atol=1e-6)


def test_planar_blocks_compute_the_body() -> None:
    """The trunk of AMD GPUs, in slices of NCHW buffers, against the network's own; two images."""
    from fastforks.restoration.models.realesrgan import model  # noqa: PLC0415

    net = RRDBNet(3, 3, num_feat=16, num_block=2, num_grow_ch=8).eval()
    x = torch.randn(2, 16, 12, 9, generator=torch.Generator().manual_seed(0)).to(memory_format=torch.channels_last)
    with torch.inference_mode():
        torch.testing.assert_close(model._planar_blocks(x, model._blocks(net)), net.body(x), rtol=0, atol=1e-5)
