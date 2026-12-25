"""DAT: the card's variants, the SDPA attention with cached biases / masks and folded BatchNorms against the vendored
upstream network, the float16 last-group scaling, export."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from fastforks import restoration
from fastforks._core import registry
from fastforks._core.bench import synthetic_image
from fastforks.restoration.models.dat.net import DAT

if TYPE_CHECKING:
    from pathlib import Path

VARIANTS = ("dat-x4", "dat-2-x4", "dat-light-x4")


def _cards() -> dict:
    return {v.id: (c, v) for c, v in registry.cards("restoration").values() if c.family == "dat"}


def _net(p: dict) -> DAT:
    return DAT(
        upscale=p["scale"], in_chans=3, img_size=p["img_size"], img_range=1.0, split_size=p["split"], depth=p["depths"],
        embed_dim=p["embed_dim"], num_heads=p["heads"], expansion_factor=p["expansion"], resi_connection=p["resi"],
        upsampler=p["upsampler"],
    ).eval()  # fmt: skip


def _randomize(net: DAT) -> None:
    """Random BatchNorm statistics (upstream initializes them to the identity), so the folding is tested."""
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.normal_(0, 0.5)
            m.running_var.uniform_(0.5, 2)
            m.weight.data.normal_(1, 0.2)
            m.bias.data.normal_(0, 0.2)


def test_card_variants() -> None:
    assert sorted(_cards()) == sorted(VARIANTS)


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:torch.meshgrid")  # upstream network, built here directly
def test_matches_vendored_upstream(tmp_path: Path) -> None:
    ref = "dat-light-x4"  # the small variant: 18 blocks of both attentions, shifted-window masks, BatchNorms
    card, variant = _cards()[ref]
    p = {**card.params, **variant.params}
    torch.manual_seed(0)
    net = _net(p)
    _randomize(net)
    torch.save({p["key"]: net.state_dict()}, tmp_path / "w.pth")
    m = restoration.load(ref, weights=tmp_path / "w.pth", device="cpu", dtype="float32")
    h, w, s = 21, 37, p["scale"]
    img = synthetic_image(h, w, torch.device("cpu"))
    with torch.inference_mode():
        want = net(img)  # upstream: position-bias MLP, CPU masks per call, BatchNorm, matmul + softmax attention
        raw = m._runner(img)["image"]
        exported = m.module()(img)
    torch.testing.assert_close(raw, want, rtol=1e-4, atol=1e-4 * float(want.abs().max()))
    got = m(img).image
    assert got.shape == (1, 3, h * s, w * s)
    torch.testing.assert_close(got, raw.clamp(0, 1), rtol=0, atol=1e-6)
    torch.testing.assert_close(exported, got, rtol=0, atol=1e-6)


@pytest.mark.filterwarnings("ignore:torch.meshgrid")
@pytest.mark.parametrize("resi", ["1conv", "3conv"])
def test_last_group_scale(resi: str) -> None:
    """The float16 runner's scaled last residual group: the same features after the LayerNorm (its eps scaled)."""
    from fastforks.restoration.models.dat import model  # noqa: PLC0415

    torch.manual_seed(0)
    p = {"scale": 2, "img_size": 16, "split": [4, 8], "depths": [2, 2], "embed_dim": 32, "heads": [2, 2],
         "expansion": 2, "resi": resi, "upsampler": "pixelshuffle"}  # fmt: skip
    net = _net(p)
    x = torch.rand(1, 3, 16, 24)
    with torch.inference_mode():
        want = net.forward_features(net.conv_first(x))
        model._scale_last_group(net)
        got = net.forward_features(net.conv_first(x))
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
def test_interaction_strided_tokens() -> None:
    from fastforks.kernels.dat_interaction import interaction  # noqa: PLC0415

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(shape, dtype=torch.float16, device="cuda")

    channel = rand(2, 11, 33).transpose(1, 2)
    spatial = rand(2, 33, 22)[:, :, ::2]
    channel_logits, spatial_logits = rand(2, 1, 11), rand(2, 33, 1)
    result = interaction(channel, spatial, channel_logits, spatial_logits)
    assert result.is_contiguous()
    assert torch.equal(result, channel * channel_logits.sigmoid() + spatial * spatial_logits.sigmoid())


@pytest.mark.gpu
@pytest.mark.parametrize("c", [8, 60, 180])
def test_interaction_dense_channels(c: int) -> None:
    """Rows of dense channels, 8 per thread (padded rows, a slice of wider ones): the same bits as the torch ops."""
    from fastforks.kernels.dat_interaction import interaction  # noqa: PLC0415

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(shape, dtype=torch.float16, device="cuda")

    channel, spatial = rand(2, 7, c + 4)[..., :c], rand(2, 7, 2 * c)[..., c:]
    channel_logits, spatial_logits = rand(2, 1, c), rand(2, 7, 1)
    result = interaction(channel, spatial, channel_logits, spatial_logits)
    assert torch.equal(result, channel * channel_logits.sigmoid() + spatial * spatial_logits.sigmoid())


@pytest.mark.gpu
@pytest.mark.parametrize("scale", [2, 3])
def test_pixel_shuffle(scale: int) -> None:
    """One pass equals `nn.PixelShuffle`, exactly."""
    from fastforks.kernels.dat_interaction import pixel_shuffle  # noqa: PLC0415

    g = torch.Generator(device="cuda").manual_seed(5)
    k = 24 * scale**2
    x = torch.randn(2, k, 7, 11, device="cuda", dtype=torch.float16, generator=g).to(memory_format=torch.channels_last)
    expected = torch.pixel_shuffle(x, scale)
    got = pixel_shuffle(x, scale)
    assert got.is_contiguous(memory_format=torch.channels_last)
    assert torch.equal(got, expected)


@pytest.mark.gpu
@torch.inference_mode()
def test_fused_upsampler_matches_modules() -> None:
    """`fuse_pixelshuffle` is bit-equal; a three-channel tail keeps its `nn.PixelShuffle`."""
    from fastforks._core.patch import override  # noqa: PLC0415
    from fastforks.kernels import cudnn_hacc  # noqa: PLC0415
    from fastforks.shared.swin_sr.fused_upsample import fuse_pixelshuffle  # noqa: PLC0415

    torch.manual_seed(3)
    conv, shuffle = torch.nn.Conv2d, torch.nn.PixelShuffle
    net = torch.nn.Sequential(conv(16, 64, 3, 1, 1), shuffle(2), conv(16, 12, 3, 1, 1), shuffle(2)).cuda().half()
    x = torch.randn(2, 16, 9, 13, device="cuda", dtype=torch.float16)
    cudnn_hacc.load(x.device)
    net.to(memory_format=torch.channels_last)  # ty: ignore[no-matching-overload]
    for m in (net[0], net[2]):
        override(m, cudnn_hacc.module_conv)
    expected = net(x)
    fuse_pixelshuffle(net)
    assert [type(m) is shuffle for m in (net[1], net[3])] == [False, True]
    assert torch.equal(net(x), expected)


@pytest.mark.gpu
def test_ffn_stripes_keep_the_depthwise_halo(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stripes of 7 and 8 rows, two images: the same as the feed-forward on the whole map."""
    from fastforks.restoration.models.dat import model  # noqa: PLC0415
    from fastforks.restoration.models.dat.net.dat_arch import SGFN  # noqa: PLC0415

    torch.manual_seed(4)
    block, (h, w) = torch.nn.Module(), (22, 13)
    block.norm2, block.ffn = torch.nn.LayerNorm(48), SGFN(48, 96)
    block.half().cuda().eval()
    fc1 = block.ffn.fc1
    vars(block.ffn)["_fc1"] = list(zip(fc1.weight.chunk(2), fc1.bias.chunk(2), strict=True))
    x = torch.randn(2, h * w, 48, dtype=torch.float16, device="cuda")
    with torch.inference_mode():
        want = x + model._ffn(block.ffn, block.norm2(x), h, w)
        whole = model._cuda_ffn_(block, x, h, w)
        monkeypatch.setattr(model, "_FFN_STRIPE_BYTES", 0)
        stripes = model._cuda_ffn_(block, x, h, w)  # over `x`
    torch.testing.assert_close(whole, want, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(stripes, want, atol=2e-3, rtol=2e-3)


def _window_reference(qkv: torch.Tensor, bias: torch.Tensor, window: tuple[int, int], shift: tuple[int, int],
                      scale: float) -> torch.Tensor:  # fmt: skip
    """Upstream's path in float32: roll, windows, scores + bias + calculate_mask's -100 zones, softmax, unroll."""
    (hs, ws), (sh, sw) = window, shift
    _, b, h, w, c = qkv.shape
    heads = bias.shape[0]
    x = qkv.float().roll((-sh, -sw), (2, 3)).view(3, b, h // hs, hs, w // ws, ws, heads, c // heads)
    q, k, v = x.permute(0, 1, 2, 4, 6, 3, 5, 7).reshape(3, -1, heads, hs * ws, c // heads)
    s = q @ k.transpose(-1, -2) * scale + bias.float()
    if sh or sw:
        zy = torch.zeros(h, dtype=torch.long)
        zy[h - hs :], zy[h - sh :] = 1, 2 if sh else 1
        zx = torch.zeros(w, dtype=torch.long)
        zx[w - ws :], zx[w - sw :] = 1, 2 if sw else 1
        zone = (zy[:, None] * 3 + zx[None]).view(h // hs, hs, w // ws, ws).permute(0, 2, 1, 3).reshape(-1, hs * ws)
        mask = (zone[:, :, None] != zone[:, None, :]).float() * -100.0
        s = s.view(b, -1, heads, hs * ws, hs * ws) + mask.to(s.device)[None, :, None]
    y = (s.reshape(-1, heads, hs * ws, hs * ws).softmax(-1) @ v).view(b, h // hs, w // ws, heads, hs, ws, -1)
    return y.permute(0, 1, 4, 2, 5, 3, 6).reshape(b, h, w, c).roll((sh, sw), (1, 2))


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:torch.meshgrid")  # upstream Spatial_Attention, built here directly
@pytest.mark.parametrize(
    ("d", "window", "shift"), [(10, (8, 32), (0, 0)), (10, (32, 8), (16, 4)), (30, (8, 32), (4, 16))]
)
def test_window_attention(d: int, window: tuple[int, int], shift: tuple[int, int]) -> None:
    """The fused window kernel on strided channel slices against upstream's roll / window / mask path."""
    from fastforks.kernels.dat_interaction import window_attention  # noqa: PLC0415
    from fastforks.restoration.models.dat.net.dat_arch import Spatial_Attention  # noqa: PLC0415
    from fastforks.shared.swin_sr.token_attention import position_table  # noqa: PLC0415

    torch.manual_seed(0)
    heads, (hs, ws) = 3, window
    c, b, h, w = heads * d, 2, 64, 96
    attn = Spatial_Attention(
        c, 0 if window[0] < window[1] else 1, split_size=[min(window), max(window)], num_heads=heads
    )
    assert (attn.H_sp, attn.W_sp) == window
    n = hs * ws
    i, j = torch.arange(n) // ws, torch.arange(n) % ws
    rel = (i[:, None] - i[None] + hs - 1) * (2 * ws - 1) + j[:, None] - j[None] + ws - 1
    attn.register_buffer("bias", torch.randn(heads, (2 * hs - 1) * (2 * ws - 1))[:, rel].half())
    table = position_table(attn.get_buffer("bias"), window).cuda()
    tokens = torch.randn(b, h, w, 3, 2 * c + 2, dtype=torch.float16, device="cuda")  # the other branch's channels
    qkv = tokens[..., 2 : c + 2].permute(3, 0, 1, 2, 4)  # [3, b, h, w, c] with the real call's strides
    out = torch.full((b, h, w, 2 * c), float("nan"), dtype=torch.float16, device="cuda")
    window_attention(qkv, table, out[..., c:], window, shift, d**-0.5)
    want = _window_reference(qkv, attn.get_buffer("bias").cuda(), window, shift, d**-0.5)
    assert out[..., :c].isnan().all()
    torch.testing.assert_close(out[..., c:].float(), want, atol=4e-3, rtol=1e-2)
