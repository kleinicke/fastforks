"""The `deform_conv` kernel library: weight packing, fit rules and argument checks (CPU), parity (GPU)."""

from types import SimpleNamespace

import pytest
import torch

from fastforks.kernels import deform_conv as dk

CL = torch.channels_last


def test_pack_weight_layout():
    w = torch.randn(40, 32, 3, 3)
    p = dk.pack_weight(w)
    assert p.shape == (9 * 32, 48)
    assert p.dtype == torch.float16
    assert p.is_contiguous()
    # row tap * C + c, column o; zero padding columns
    assert torch.equal(p[(1 * 3 + 2) * 32 + 5, :40], w[:, 5, 1, 2].half())
    assert not p[:, 40:].any()


@pytest.mark.parametrize(
    ("c", "dg", "fits"),
    [
        (32, 2, True),
        (16, 2, True),
        (256, 2, True),
        (48, 1, True),
        (24, 1, False),
        (32, 8, False),
        (40, 1, False),
        (48, 2, True),
    ],
)
def test_fit_reason(c, dg, fits):
    assert (dk.fit_reason(c, dg) is None) == fits


@pytest.mark.parametrize(
    ("h", "w", "stride", "dil", "dg", "modulated"),
    [
        (1, 12, 1, 1, 1, False),
        (5, 1, 1, 2, 2, True),
        (1, 1, 1, 1, 1, True),
        (2, 7, 2, 1, 1, False),
        (6, 9, 1, 1, 2, True),
    ],
)
def test_plain_op_matches_torchvision(h, w, stride, dil, dg, modulated):  # noqa: PLR0913, PLR0917 - geometry
    """`fastforks.shared.deform_conv` (the plain-PyTorch op of AANet, ALIKED and BiRefNet) is torchvision's
    `deform_conv2d`, also on one-pixel axes (zeros around the pixel, not the pixel itself)."""
    ops = pytest.importorskip("torchvision.ops")
    from fastforks.shared.deform_conv import modulated_deform_conv  # noqa: PLC0415

    g = torch.Generator().manual_seed(h * w)
    c, o, k = 8, 6, 9
    ho, wo = (h - 1) // stride + 1, (w - 1) // stride + 1
    shapes = [(2, c, h, w), (2, dg * 2 * k, ho, wo), (2, dg * k, ho, wo), (o, c, 3, 3), (o,)]
    x, off, mask, wt, bias = (torch.randn(n, generator=g, dtype=torch.float64) for n in shapes)
    off, mask = off * 2, mask.sigmoid() if modulated else None
    args = (x, off, mask, wt, bias)
    got = modulated_deform_conv(*(None if t is None else t.float() for t in args), stride, dil, dil, 1, dg)
    want = ops.deform_conv2d(x, off, wt, bias, stride, dil, dil, mask)
    assert got.shape == want.shape
    torch.testing.assert_close(got.double(), want, atol=1e-4, rtol=1e-4)


def _args(c=32, o=32, h=12, w=14, dg=2, om_channels=None):  # noqa: PLR0913, PLR0917 - geometry
    x = torch.zeros(1, c, h, w, dtype=torch.float16).contiguous(memory_format=CL)
    om = torch.zeros(1, om_channels or dg * 27, h, w, dtype=torch.float16).contiguous(memory_format=CL)
    return x, om, dk.pack_weight(torch.zeros(o, c, 3, 3)), o, (3, 3), (1, 1), (2, 2), (2, 2), dg, 2.0


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"c": 24}, r"16 \| C"),
        ({"om_channels": 36}, "need 54 channels"),
    ],
)
def test_rejects_misfit_arguments(change, match):
    with pytest.raises(ValueError, match=match):
        dk.deform_conv(*_args(**change))


def test_rejects_nchw_input():
    x, *rest = _args()
    with pytest.raises(ValueError, match="channels-last fp16"):
        dk.deform_conv(x.contiguous(), *rest)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("b", "c", "o", "h", "w", "stride", "dil", "dg", "modulated"),
    [
        (1, 32, 32, 40, 52, 1, 2, 2, True),
        (1, 64, 96, 25, 35, 2, 2, 2, True),
        (1, 192, 96, 17, 23, 1, 2, 2, True),
        (1, 16, 16, 15, 21, 1, 2, 2, True),
        (2, 48, 40, 17, 23, 1, 1, 1, False),
        (1, 64, 200, 13, 19, 1, 2, 4, True),
        (1, 32, 32, 1, 12, 1, 1, 1, False),  # ALIKED's block4 on a 32-pixel-high image
        (1, 16, 16, 9, 1, 1, 1, 2, True),
    ],
)
def test_matches_reference(b, c, o, h, w, stride, dil, dg, modulated):  # noqa: PLR0913, PLR0917 - geometry
    from fastforks.stereo.models.aanet.net.deform_conv import modulated_deform_conv  # noqa: PLC0415

    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    dev = torch.device("cuda")
    g = torch.Generator(device="cpu").manual_seed(0)
    k = 9
    ho, wo = (h - 1) // stride + 1, (w - 1) // stride + 1
    x = torch.randn(b, c, h, w, generator=g).half().to(dev).contiguous(memory_format=CL)
    off = torch.randn(b, dg * 2 * k, ho, wo, generator=g) * 3
    logit = torch.randn(b, dg * k, ho, wo, generator=g)
    om = (torch.cat([off, logit], 1) if modulated else off).half().to(dev).contiguous(memory_format=CL)
    wt = (torch.randn(o, c, 3, 3, generator=g) / (c * 9) ** 0.5).to(dev)
    s, t = (torch.rand(o, generator=g) + 0.5).to(dev), torch.randn(o, generator=g).to(dev)
    mask = om[:, dg * 2 * k :].sigmoid() * 2 if modulated else None
    ref = modulated_deform_conv(x, om[:, : dg * 2 * k], mask, wt.half(), None, stride, dil, dil, 1, dg).float()
    ref = torch.relu(ref * s.view(1, -1, 1, 1) + t.view(1, -1, 1, 1))
    got = dk.deform_conv(
        x, om, dk.pack_weight(wt), o, (3, 3), (stride, stride), (dil, dil), (dil, dil), dg,
        2.0 if modulated else None, s, t, dk.ACT_RELU,
    )  # fmt: skip
    assert got.shape == ref.shape
    assert got.is_contiguous(memory_format=CL)
    torch.testing.assert_close(got.float(), ref, atol=2e-2, rtol=1e-2)


@pytest.mark.parametrize(
    ("op", "pixels", "kernel"),
    [
        (64, 96 * 128, "deform_conv_fwd_m64n64"),  # ALIKED block3 at 768x1024: 2 waves of 128 x 128, 2 of 64 x 64
        (64, 72 * 128, "deform_conv_fwd_m64n64"),  # ... at 1080x1920: one wave of either, the 64 x 64 one shorter
        (128, 24 * 32, "deform_conv_fwd_m32"),  # ALIKED block4 at 768x1024: 6 blocks of 128 x 128 on 36 SMs
        (128, 144 * 128, "deform_conv_fwd"),  # 2 waves of 128 x 128, 4 of 32 x 128
        (16, 30 * 128, "deform_conv_fwd"),
        (256, 24 * 32, "deform_conv_fwd_n256p"),
    ],
)
def test_variant_counts_waves(monkeypatch, op, pixels, kernel):
    """On a discrete GPU (36 SMs here) the tile with the fewest weighted waves of resident blocks runs."""
    monkeypatch.setattr(dk, "_integrated", lambda _device: False)
    monkeypatch.setattr(dk, "_sms", lambda _device: 36)
    lib = SimpleNamespace(symbols=set(dk.SIGNATURES))
    assert dk._variant(lib, torch.device("cpu"), op, op, pixels)[0] == kernel


def test_integrated_gpus_keep_the_unpipelined_n256(monkeypatch):
    monkeypatch.setattr(dk, "_integrated", lambda _device: True)
    lib = SimpleNamespace(symbols=set(dk.SIGNATURES))
    assert dk._variant(lib, torch.device("cpu"), 256, 64, 24 * 32)[0] == "deform_conv_fwd_n256"


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("c", "o", "h", "w", "dg"),
    [
        (32, 32, 37, 53, 2),
        (16, 16, 15, 21, 2),
        (64, 24, 21, 29, 2),
        (64, 64, 33, 41, 2),
        (48, 40, 17, 23, 1),
        (128, 128, 13, 19, 1),
        (96, 96, 12, 20, 2),
        (64, 256, 19, 27, 1),
    ],
)
def test_narrow_tiles_match_the_base_kernel(c, o, h, w, dg):
    """The narrow, small and pipelined tiles (`_n32ft` / `_n64` / `_m64n64` / `_m32` / `_n256` / `_n256p`) equal the
    128 x 128 kernel bit for bit."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    dev = torch.device("cuda")
    lib = dk.load(dev)
    if "deform_conv_fwd_n64" not in lib.symbols:
        pytest.skip("a deform_conv build without the narrow tiles")
    g = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn(1, c, h, w, generator=g).half().to(dev).contiguous(memory_format=CL)
    om = (torch.randn(1, dg * 27, h, w, generator=g) * 3).half().to(dev).contiguous(memory_format=CL)
    wt = dk.pack_weight((torch.randn(o, c, 3, 3, generator=g) / (c * 9) ** 0.5).to(dev))
    op = wt.shape[1]
    outs = []
    tiles = [("deform_conv_fwd", 128, 128), ("deform_conv_fwd_n64", 128, 64), ("deform_conv_fwd_n32ft", 128, 32)]
    if "deform_conv_fwd_m32" in lib.symbols:
        tiles += [("deform_conv_fwd_m64n64", 64, 64), ("deform_conv_fwd_m32", 32, 128)]
    tiles += [(n, 64, 256) for n in ("deform_conv_fwd_n256", "deform_conv_fwd_n256p") if n in lib.symbols]
    for name, tm, tn in tiles:
        if op > tn and name != "deform_conv_fwd":  # the base kernel takes any width in blocks of 128 channels
            continue
        y = torch.zeros((1, o, h, w), device=dev, dtype=torch.float16).contiguous(memory_format=CL)
        grid = (-(-h * w // tm), -(-op // tn), 1)
        lib.launch(
            name, grid, (256, 1, 1),
            x, om, wt, None, None, y, 1, h, w, c, c, h, w, om.shape[1], o, op, o,
            1, 1, 2, 2, 2, 2, 3, 3, dg, 1, 2.0, 0,
        )  # fmt: skip
        outs.append(y)
    assert len(outs) >= 2
    for y in outs[1:]:
        assert torch.equal(y, outs[0])


def test_output_requires_an_independent_channels_last_slice():
    x, *args = _args()
    invalid = (
        x,
        x.view_as(x),
        x.contiguous(),
        x.float(),
        x[:, :16],
        x.clone().requires_grad_(),
        torch.empty(1, 32, 12, 16, dtype=x.dtype, memory_format=CL)[:, :, :, :14],
    )
    for out in invalid:
        with pytest.raises(ValueError, match="independent channels-last"):
            dk.deform_conv(x, *args, out=out)


@pytest.mark.gpu
@pytest.mark.parametrize(("channels", "start", "end"), [(32, 8, 8), (256, 256, 256), (200, 1, 7), (33, 3, 5)])
def test_output_channel_slice_preserves_neighbors(channels, start, end):
    torch.manual_seed(3)
    b, c, h, w = 2, 32, 11, 13
    x = torch.randn(b, c, h, w, dtype=torch.float16, device="cuda").contiguous(memory_format=CL)
    om = torch.randn(b, 27, h, w, dtype=torch.float16, device="cuda").contiguous(memory_format=CL)
    weight = dk.pack_weight(torch.randn(channels, c, 3, 3, device="cuda") * 0.02)
    args = (x, om, weight, channels, (3, 3), (1, 1), (1, 1), (1, 1), 1, 2.0)
    expected = dk.deform_conv(*args)
    joined = torch.empty(b, start + channels + end, h, w, dtype=x.dtype, device=x.device, memory_format=CL)
    joined.fill_(-9)
    out = joined[:, start:-end]
    assert dk.deform_conv(*args, out=out) is out
    assert torch.equal(out, expected)
    assert (joined[:, :start] == -9).all()
    assert (joined[:, -end:] == -9).all()
